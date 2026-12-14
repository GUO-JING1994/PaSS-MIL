#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble data, model, optimizer, and output paths before training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from models.losses import (
    ClassBalancedFocalLoss,
    CoxSurvLoss,
    CrossEntropySurvLoss,
    NLLSurvLoss,
    compute_class_weights,
    resolve_class_weight_strategy,
)
from models.registry import ModelRegistry
from utils.checkpoint import load_model_state_dict
from utils.optim import build_optimizer, build_scheduler
from data import (
    build_train_loader,
    collect_labeled_pt_files,
    collect_lung_pt_files,
    compute_label_distribution,
    fit_survival_labels_from_training,
    load_graph,
    load_label_map,
    load_survival_labels,
    maybe_limit,
    split_dataset_paths,
)


@dataclass
class BootstrapArtifacts:
    label_map: Dict[str, int]
    task_type: str
    survival_time_map: Dict[str, float] | None
    survival_censorship_map: Dict[str, float] | None
    survival_bins: List[float] | None
    train_paths: List[Path]
    val_paths: List[Path]
    test_paths: List[Path]
    split_strategy: str
    in_channels: int
    ddp_model: nn.Module
    criterion: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: Any
    train_sampler: Any
    train_loader: Any
    train_label_dist: List[int]
    val_label_dist: List[int]
    test_label_dist: List[int]
    out_dir: Path | None
    best_ckpt: Path | None


SplitOverride = Tuple[Sequence[Path], Sequence[Path], Sequence[Path], str]


def _cfg_dict(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def _normalize_task_type(raw: Any) -> str:
    if raw is None:
        return "classification"
    text = str(raw).strip().lower()
    if not text:
        return "classification"
    if text in {"class", "cls", "classification"}:
        return "classification"
    if text in {"survival", "surv"}:
        return "survival"
    raise ValueError(f"Unsupported task_type: {raw}")


def _resolve_lung_dirs(config: Any) -> Tuple[Path, Path]:
    paths_cfg = getattr(config.data, "paths", None)
    roots_cfg = getattr(config.data, "roots", None)

    luad_dir = None
    lusc_dir = None
    if paths_cfg is not None:
        luad_dir = getattr(paths_cfg, "luad_pyg_dir", None)
        lusc_dir = getattr(paths_cfg, "lusc_pyg_dir", None)

    if not luad_dir or not lusc_dir:
        pyg_root = None
        if roots_cfg is not None:
            pyg_root = getattr(roots_cfg, "pyg_dir", None)
        if pyg_root:
            luad_dir = luad_dir or str(Path(str(pyg_root)) / "LUAD_pyg")
            lusc_dir = lusc_dir or str(Path(str(pyg_root)) / "LUSC_pyg")

    if not luad_dir or not lusc_dir:
        raise ValueError("Lung dataset requires data.paths.luad_pyg_dir and data.paths.lusc_pyg_dir.")

    return Path(luad_dir), Path(lusc_dir)


def _resolve_label_csv_for_dataset(
    dataset_name: str,
    task_type: str,
    config: Any,
) -> Path | None:
    """Resolve the label CSV implied by dataset task and BRACS granularity.

    BRCA and BRACS presets intentionally keep a compact default path. This
    resolver selects the task-specific CSV before label loading so a supplied
    classification or survival task cannot silently use the other protocol.
    """
    label_dir = Path(str(getattr(config.data.roots, "label_dir", "")))
    if not label_dir or not str(label_dir):
        return None

    if dataset_name == "brca":
        if task_type == "survival":
            return label_dir / "survival" / "BRCA.csv"
        else:
            return label_dir / "classification" / "BRCA.csv"

    if dataset_name == "bracs":
        granularity = getattr(config.data, "classification_granularity", None)
        if granularity is None:
            raise ValueError(
                "BRACS dataset requires data.classification_granularity to be set (3 or 7)."
            )
        try:
            gran = int(granularity)
        except (TypeError, ValueError):
            raise ValueError(
                f"BRACS classification_granularity must be 3 or 7, got: {granularity}"
            )
        if gran not in (3, 7):
            raise ValueError(
                f"BRACS classification_granularity must be 3 or 7, got: {gran}"
            )
        return label_dir / "classification" / f"BRACS_{gran}.csv"

    return None


def resolve_dataset_artifacts(config: Any) -> Tuple[
    Dict[str, int],
    List[Path],
    Dict[str, float] | None,
    Dict[str, float] | None,
    List[float] | None,
    int,
    str,
]:
    dataset_name = str(getattr(config.data, "dataset", "")).strip().lower()
    raw_task_type = getattr(config.data, "task_type", None)

    # BRCA and BRACS require an explicit task to avoid ambiguous label files.
    if dataset_name in {"brca", "bracs"}:
        if raw_task_type is None or str(raw_task_type).strip() == "":
            raise ValueError(
                f"Dataset '{dataset_name}' requires explicit data.task_type in config "
                f"('classification' or 'survival')."
            )

    # BRACS is classification-only and requires its label granularity.
    if dataset_name == "bracs":
        task_type = _normalize_task_type(raw_task_type)
        if task_type != "classification":
            raise ValueError("BRACS dataset only supports classification task_type.")
        granularity = getattr(config.data, "classification_granularity", None)
        if granularity is None:
            raise ValueError(
                "BRACS dataset requires data.classification_granularity=3 or 7."
            )
        gran = int(granularity)
        if gran not in (3, 7):
            raise ValueError(f"BRACS classification_granularity must be 3 or 7, got: {gran}")
        # Derive class count from granularity so presets cannot disagree with labels.
        config.data.num_classes = gran
    else:
        task_type = _normalize_task_type(raw_task_type)

    if task_type not in {"classification", "survival"}:
        raise ValueError(f"Unsupported task_type: {task_type}")

    strict_headers = bool(getattr(config.data, "strict_headers", True))
    csv_cfg = dict(getattr(config.data, "csv", {}) or {})
    slide_id_col = str(csv_cfg.get("id_column", "slide_id"))
    label_col = str(csv_cfg.get("label_column", "label"))
    time_col = str(csv_cfg.get("survival_time_column", "survival_months"))
    censorship_col = str(csv_cfg.get("censorship_column", "censorship"))

    # Resolve BRCA/BRACS task-specific labels before generic CSV loading.
    dynamic_csv = _resolve_label_csv_for_dataset(dataset_name, task_type, config)
    if dynamic_csv is not None:
        config.data.paths.label_csv = str(dynamic_csv)

    label_csv = getattr(config.data.paths, "label_csv", None)
    label_csv_path = Path(label_csv) if label_csv else None

    survival_time_map: Dict[str, float] | None = None
    survival_censorship_map: Dict[str, float] | None = None
    survival_bins: List[float] | None = None

    if dataset_name == "lung":
        if task_type != "classification":
            raise ValueError("Lung dataset only supports classification task.")
        luad_dir, lusc_dir = _resolve_lung_dirs(config)
        all_paths, label_map = collect_lung_pt_files(luad_dir, lusc_dir)
        num_classes = 2
    else:
        if label_csv_path is None:
            raise ValueError("data.paths.label_csv is required.")

        if task_type == "survival":
            if str(getattr(config.data, "label_source", "csv")).strip().lower() != "csv":
                raise ValueError("Survival task requires data.label_source=csv.")

            survival_cfg = dict(getattr(config.data, "survival", {}) or {})
            n_bins = int(survival_cfg.get("n_bins", getattr(config.data, "num_classes", 0) or 0))
            if n_bins <= 0:
                raise ValueError("Survival task requires data.survival.n_bins > 0.")

            survival_data = load_survival_labels(
                label_csv_path,
                n_bins=n_bins,
                slide_id_col=slide_id_col,
                time_col=time_col,
                censorship_col=censorship_col,
                strict_headers=strict_headers,
            )
            label_map = survival_data.label_map
            survival_time_map = survival_data.time_map
            survival_censorship_map = survival_data.censorship_map
            survival_bins = survival_data.bins
            num_classes = int(survival_data.n_bins)
        else:
            label_map = load_label_map(
                label_csv_path,
                slide_id_col=slide_id_col,
                label_col=label_col,
                strict_headers=strict_headers,
            )
            num_classes = int(getattr(config.data, "num_classes", 0) or 0)
            if num_classes <= 0:
                raise ValueError("data.num_classes must be set for classification tasks.")

        pyg_dir = Path(config.data.paths.pyg_dir)
        all_paths = collect_labeled_pt_files(pyg_dir, label_map)

    if not label_map:
        raise RuntimeError("Label map is empty; please check CSV headers and paths.")

    config.data.num_classes = int(num_classes)
    config.data.task_type = task_type
    return (
        label_map,
        list(all_paths),
        survival_time_map,
        survival_censorship_map,
        survival_bins,
        int(num_classes),
        task_type,
    )


def resolve_device(runtime_cfg: Any, local_rank: int, is_distributed: bool) -> torch.device:
    if torch.cuda.is_available() and str(runtime_cfg.device).lower().startswith("cuda"):
        return torch.device(f"cuda:{local_rank}" if is_distributed else "cuda")
    return torch.device("cpu")


def _build_model(config: Any, in_channels: int, device: torch.device) -> nn.Module:
    """Build a registry model while keeping all active config fields explicit."""
    model_cfg = config.model
    model_name = str(getattr(model_cfg, "name", "passmil")).strip().lower()
    mamba_cfg = _cfg_dict(getattr(model_cfg, "mamba", {}))
    mamba_mil_cfg = _cfg_dict(getattr(model_cfg, "mamba_mil", {}))
    mamba2d_cfg = _cfg_dict(getattr(model_cfg, "mamba2d", {}))
    psa_cfg = _cfg_dict(getattr(model_cfg, "psa", {}))
    s4_cfg = _cfg_dict(getattr(model_cfg, "s4", {}))
    psa_reg_terms = _cfg_dict(psa_cfg.get("reg_terms", {}))

    mamba_kwargs = {
        "d_state": int(model_cfg.mamba.d_state),
        "d_conv": int(model_cfg.mamba.d_conv),
        "expand": int(model_cfg.mamba.expand),
        "headdim": int(model_cfg.mamba.headdim),
        "ngroups": int(model_cfg.mamba.ngroups),
        "chunk_size": int(model_cfg.mamba.chunk_size),
        "use_mem_eff_path": True,
        "alpha_init": float(model_cfg.mamba.alpha_init),
        "modulation_clamp": (
            float(model_cfg.mamba.mod_clamp_min),
            float(model_cfg.mamba.mod_clamp_max),
        ),
    }
    token_backbone_kwargs = {
        "rate": int(mamba_cfg.get("sr_rate", 10)),
        "fusion": str(mamba_cfg.get("sr_fusion", "mean")),
        "n_layers": int(mamba_cfg.get("two_d_layers", 1)),
        "d_state": int(mamba_cfg.get("two_d_state", 16)),
        "max_grid_tokens": int(mamba_cfg.get("two_d_max_grid_tokens", 1024)),
        "max_grid_side": int(mamba_cfg.get("two_d_max_grid_side", 64)),
        "grid_cap_mode": str(mamba_cfg.get("two_d_grid_cap_mode", "coarsen")),
    }

    task_type = str(getattr(config.data, "task_type", "classification")).strip().lower()
    survival = task_type == "survival"

    model = ModelRegistry.build(
        model_name,
        in_channels=in_channels,
        in_dim=in_channels,  # Compatibility name for MambaMIL-style builders.
        num_classes=int(config.data.num_classes),
        n_classes=int(config.data.num_classes),  # Compatibility name for baseline builders.
        d_model=int(model_cfg.d_model),
        d_state=int(s4_cfg.get("d_state", getattr(model_cfg, "d_state", 64))),
        estimator_hidden_channels=int(model_cfg.estimator.hidden_channels),
        estimator_heads=int(model_cfg.estimator.heads),
        estimator_anchor_num=int(model_cfg.estimator.anchor_num),
        estimator_anchor_mode=str(getattr(model_cfg.estimator, "anchor_mode", "cluster_medoid")),
        estimator_signal_source=str(getattr(model_cfg.estimator, "signal_source", "structural")),
        estimator_anchor_attn_heads=int(model_cfg.estimator.anchor_attn_heads),
        estimator_attn_chunk_size=int(model_cfg.estimator.attn_chunk_size),
        estimator_score_bias_init=getattr(model_cfg.estimator, "score_bias_init", None),
        estimator_score_centering=bool(getattr(model_cfg.estimator, "score_centering", False)),
        estimator_score_center_target_mean=float(getattr(model_cfg.estimator, "score_center_target_mean", 0.5)),
        estimator_score_temperature=float(getattr(model_cfg.estimator, "score_temperature", 1.0)),
        mamba_kwargs=mamba_kwargs,
        token_backbone=str(mamba_cfg.get("backbone", "bimamba2")),
        token_backbone_kwargs=token_backbone_kwargs,
        classifier_dropout=float(model_cfg.classifier_dropout),
        ablation_cfg=dict(getattr(config, "ablation", {}) or {}),
        dropout=float(model_cfg.classifier_dropout),
        act="gelu",
        survival=survival,
        layer=int(mamba_mil_cfg.get("layer", 2)),
        rate=int(mamba_mil_cfg.get("rate", 10)),
        mamba_type=str(mamba_mil_cfg.get("type", mamba_mil_cfg.get("mamba_type", "Mamba"))),
        mambamil_dim=int(mamba2d_cfg.get("dim", mamba2d_cfg.get("mambamil_dim", 128))),
        mambamil_layer=int(mamba2d_cfg.get("layer", mamba2d_cfg.get("mambamil_layer", 1))),
        mambamil_state_dim=int(mamba2d_cfg.get("state_dim", mamba2d_cfg.get("mambamil_state_dim", 16))),
        mambamil_inner_layernorms=bool(
            mamba2d_cfg.get("inner_layernorms", mamba2d_cfg.get("mambamil_inner_layernorms", False))
        ),
        pscan=bool(mamba2d_cfg.get("pscan", True)),
        cuda_pscan=bool(mamba2d_cfg.get("cuda_pscan", False)),
        mamba_2d_pad_token=str(mamba2d_cfg.get("pad_token", mamba2d_cfg.get("mamba_2d_pad_token", "trainable"))),
        mamba_2d_patch_size=int(mamba2d_cfg.get("patch_size", mamba2d_cfg.get("mamba_2d_patch_size", 1))),
        pos_emb_type=mamba2d_cfg.get("pos_emb_type", None),
        pos_emb_dropout=float(mamba2d_cfg.get("pos_emb_dropout", 0.0)),
        patch_encoder_batch_size=int(mamba2d_cfg.get("patch_encoder_batch_size", 128)),
        attn_dim=int(psa_cfg.get("attn_dim", 128)),
        num_heads=int(psa_cfg.get("num_heads", 4)),
        depth=int(psa_cfg.get("depth", 1)),
        num_layers_adapter=int(psa_cfg.get("num_layers_adapter", 1)),
        qkv_bias=bool(psa_cfg.get("qkv_bias", True)),
        reg_terms=psa_reg_terms,
    ).to(device)

    if bool(config.runtime.compile_model):
        model = torch.compile(model)
    return model


def bootstrap_training(
    config: Any,
    device: torch.device,
    rank: int,
    world_size: int,
    local_rank: int,
    is_distributed: bool,
    is_main: bool,
    split_override: Optional[SplitOverride] = None,
    out_dir_override: Optional[Path] = None,
) -> BootstrapArtifacts:
    (
        label_map,
        all_paths,
        survival_time_map,
        survival_censorship_map,
        survival_bins,
        num_classes,
        task_type,
    ) = resolve_dataset_artifacts(config)

    if split_override is None:
        train_paths, val_paths, test_paths, split_strategy = split_dataset_paths(
            all_paths=all_paths,
            label_map=label_map,
            train_ratio=float(config.data.train_ratio),
            val_ratio=float(config.data.val_ratio),
            seed=int(config.runtime.seed),
        )
    else:
        train_paths = list(split_override[0])
        val_paths = list(split_override[1])
        test_paths = list(split_override[2])
        split_strategy = str(split_override[3])

    train_paths = maybe_limit(train_paths, int(config.data.limits.train))
    val_paths = maybe_limit(val_paths, int(config.data.limits.val))
    test_paths = maybe_limit(test_paths, int(config.data.limits.test))

    if len(train_paths) == 0 or len(val_paths) == 0:
        raise RuntimeError("Train/Val split is empty. Please check dataset or split ratios.")

    if task_type == "survival":
        if survival_time_map is None or survival_censorship_map is None:
            raise RuntimeError("Survival time/censorship maps are required.")
        survival_cfg = dict(getattr(config.data, "survival", {}) or {})
        fold_survival = fit_survival_labels_from_training(
            time_map=survival_time_map,
            censorship_map=survival_censorship_map,
            fit_slide_ids=[path.stem for path in train_paths],
            n_bins=int(survival_cfg.get("n_bins", config.data.num_classes)),
        )
        label_map = fold_survival.label_map
        survival_bins = fold_survival.bins
        num_classes = int(fold_survival.n_bins)
        config.data.num_classes = num_classes

    # Optional process-local CPU preload for repeated graph reads.
    scan_mode = getattr(config.data, "scan_mode", None)
    max_nodes = int(config.data.max_nodes)
    preload_enabled = bool(getattr(config.data, "preload", False))
    if preload_enabled:
        from data.global_cache import preload_directory

        preload_threads = int(getattr(config.data.loader, "num_workers", 8)) or 8
        _ds_name = str(getattr(config.data, "dataset", "")).strip().lower()

        if _ds_name == "lung":
            luad_dir, lusc_dir = _resolve_lung_dirs(config)
            preload_directory(str(luad_dir), max_nodes=max_nodes, scan_mode=scan_mode,
                              num_threads=preload_threads)
            preload_directory(str(lusc_dir), max_nodes=max_nodes, scan_mode=scan_mode,
                              num_threads=preload_threads)
        else:
            pyg_preload_dir = str(config.data.paths.pyg_dir)
            preload_directory(pyg_preload_dir, max_nodes=max_nodes, scan_mode=scan_mode,
                              num_threads=preload_threads)

        # Preloaded graph objects avoid worker IPC, so workers are unnecessary.
        config.data.loader.num_workers = 0

    sample_data, _, _ = load_graph(
        train_paths[0],
        label_map,
        max_nodes=max_nodes,
        scan_mode=scan_mode,
    )
    in_channels = int(sample_data.x.size(1))

    model = _build_model(config=config, in_channels=in_channels, device=device)

    # Default-off warm start for mechanism-oriented fine-tuning. Apply before
    # DDP and optimizer construction so optional freezing is respected.
    finetune_cfg = dict(getattr(config.train, "finetune", {}) or {})
    init_checkpoint = str(finetune_cfg.get("init_checkpoint", "") or "").strip()
    if init_checkpoint:
        checkpoint_path = Path(init_checkpoint).expanduser()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Fine-tune checkpoint not found: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        incompatible = load_model_state_dict(
            model,
            checkpoint,
            strict=bool(finetune_cfg.get("strict_load", True)),
        )

        if bool(finetune_cfg.get("reset_alpha", False)):
            alpha_value = float(finetune_cfg.get("alpha_value", config.model.mamba.alpha_init))
            with torch.no_grad():
                for module_name in ("mamba_fwd", "mamba_bwd"):
                    module = getattr(model, module_name, None)
                    alpha = getattr(module, "learnable_alpha", None)
                    if alpha is not None:
                        alpha.fill_(alpha_value)
                governor = getattr(getattr(model, "structural_signal_estimator", None), "governor", None)
                governor_alpha = getattr(governor, "alpha", None)
                if governor_alpha is not None:
                    governor_alpha.fill_(alpha_value)

        score_bias_shift = float(finetune_cfg.get("score_bias_shift", 0.0) or 0.0)
        if score_bias_shift != 0.0:
            score_head = getattr(getattr(model, "structural_signal_estimator", None), "score_head", None)
            score_bias = getattr(score_head, "bias", None)
            if score_bias is None:
                raise AttributeError(
                    "score_bias_shift requested but structural_signal_estimator.score_head.bias is unavailable"
                )
            with torch.no_grad():
                score_bias.add_(score_bias_shift)

        if bool(finetune_cfg.get("freeze_abmil_head", False)):
            head = getattr(model, "abmil_head", None)
            if head is None:
                raise AttributeError("freeze_abmil_head=true but model has no abmil_head")
            for parameter in head.parameters():
                parameter.requires_grad = False

        if bool(finetune_cfg.get("freeze_estimator", False)):
            estimator = getattr(model, "structural_signal_estimator", None)
            if estimator is None:
                raise AttributeError("freeze_estimator=true but model has no StructuralSignalEstimator")
            for parameter in estimator.parameters():
                parameter.requires_grad = False

        if is_main:
            missing = list(getattr(incompatible, "missing_keys", []))
            unexpected = list(getattr(incompatible, "unexpected_keys", []))
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            print(
                f"[FineTune] loaded={checkpoint_path} "
                f"reset_alpha={bool(finetune_cfg.get('reset_alpha', False))} "
                f"score_bias_shift={score_bias_shift:g} "
                f"freeze_abmil_head={bool(finetune_cfg.get('freeze_abmil_head', False))} "
                f"freeze_estimator={bool(finetune_cfg.get('freeze_estimator', False))} "
                f"trainable={trainable}/{total} missing={len(missing)} unexpected={len(unexpected)}"
            )

    if is_distributed:
        ddp_model: nn.Module = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    else:
        ddp_model = model

    num_classes = int(config.data.num_classes)
    train_label_dist = compute_label_distribution(train_paths, label_map, num_classes)
    val_label_dist = compute_label_distribution(val_paths, label_map, num_classes)
    test_label_dist = compute_label_distribution(test_paths, label_map, num_classes)

    if task_type == "survival":
        metric_type = str(getattr(config.eval, "metric_type", "")).strip().lower()
        if metric_type not in {"c_index"}:
            raise ValueError("Survival task requires eval.metric_type=c_index.")

    if task_type == "survival":
        surv_cfg = dict(getattr(config.data, "survival", {}) or {})
        loss_type = str(surv_cfg.get("loss_type", "nll")).strip().lower()
        alpha = float(surv_cfg.get("alpha", 0.15))
        if loss_type in {"nll", "nll_loss"}:
            criterion = NLLSurvLoss(alpha=alpha)
        elif loss_type in {"ce", "cross_entropy"}:
            criterion = CrossEntropySurvLoss(alpha=alpha)
        elif loss_type in {"cox", "coxph"}:
            if int(num_classes) != 1:
                raise ValueError("Cox loss requires data.survival.n_bins=1 (num_classes=1).")
            criterion = CoxSurvLoss()
        else:
            raise ValueError(f"Unsupported survival loss_type: {loss_type}")
    else:
        loss_type = str(getattr(config.train, "loss_type", "ce")).strip().lower()
        class_weight_strategy = str(
            getattr(config.train, "class_weight_strategy", "none")
        ).strip().lower()
        if class_weight_strategy == "none" and bool(config.train.use_class_weight):
            class_weight_strategy = "inverse_freq"
        if loss_type == "cb_focal" and class_weight_strategy == "none":
            class_weight_strategy = "effective_num"
        if class_weight_strategy == "auto":
            class_weight_strategy = resolve_class_weight_strategy("auto", train_label_dist)

        class_weights = None
        if class_weight_strategy != "none":
            class_weights = compute_class_weights(
                class_counts=train_label_dist,
                strategy=class_weight_strategy,
                beta=float(getattr(config.train, "class_weight_beta", 0.9999)),
                normalize=bool(getattr(config.train, "class_weight_normalize", True)),
            ).to(device)

        if loss_type == "cb_focal":
            criterion = ClassBalancedFocalLoss(
                gamma=float(getattr(config.train, "focal_gamma", 2.0)),
                class_weights=class_weights,
            )
        elif loss_type in {"ce", "cross_entropy"}:
            criterion = nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=max(0.0, float(config.train.label_smoothing)),
            )
        else:
            raise ValueError(f"Unsupported loss_type: {config.train.loss_type}")
    optimizer = build_optimizer(config, ddp_model)
    scheduler = build_scheduler(config, optimizer)

    _, train_sampler, train_loader = build_train_loader(
        train_paths=train_paths,
        batch_size=int(config.data.loader.batch_size),
        num_workers=int(config.data.loader.num_workers),
        pin_memory=bool(config.data.loader.pin_memory),
        rank=rank,
        world_size=world_size,
        prefetch_factor=int(getattr(config.data.loader, "prefetch_factor", 2)),
        persistent_workers=bool(getattr(config.data.loader, "persistent_workers", True)),
        seed=int(getattr(config.runtime, "seed", 0)),
    )

    out_dir: Path | None = None
    best_ckpt: Path | None = None
    if is_main:
        if out_dir_override is not None:
            out_dir = Path(out_dir_override)
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            tag = str(config.project.output_tag)
            out_root = Path(config.data.paths.output_root)
            out_dir = out_root / f"{stamp}_{config.data.dataset}_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt = out_dir / "best.pt"

    return BootstrapArtifacts(
        label_map=label_map,
        task_type=task_type,
        survival_time_map=survival_time_map,
        survival_censorship_map=survival_censorship_map,
        survival_bins=survival_bins,
        train_paths=train_paths,
        val_paths=val_paths,
        test_paths=test_paths,
        split_strategy=split_strategy,
        in_channels=in_channels,
        ddp_model=ddp_model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_sampler=train_sampler,
        train_loader=train_loader,
        train_label_dist=train_label_dist,
        val_label_dist=val_label_dist,
        test_label_dist=test_label_dist,
        out_dir=out_dir,
        best_ckpt=best_ckpt,
    )
