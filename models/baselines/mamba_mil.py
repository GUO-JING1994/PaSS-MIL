"""MambaMIL reference-baseline wrapper.

Adapted from the MambaMIL reference implementation. The local code loads an
optional source checkout and standardizes its MIL aggregation interface through
``ABMILHead``. See ``third_party/LICENSES.md`` for source and license details.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn
from mamba_ssm.modules.mamba_simple import Mamba

from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple


_THIRD_PARTY_ROOT = Path(
    os.environ.get("PASSMIL_THIRD_PARTY_DIR", Path(__file__).resolve().parents[2] / "third_party")
)
_MAMBAMIL_SSM_ROOT = _THIRD_PARTY_ROOT / "MambaMIL" / "mamba" / "mamba_ssm"


def _ensure_package(name: str, path: Path) -> ModuleType:
    module = sys.modules.get(name)
    if module is None:
        module = ModuleType(name)
        module.__path__ = [str(path)]  # type: ignore[attr-defined]
        sys.modules[name] = module
    elif not hasattr(module, "__path__"):
        module.__path__ = [str(path)]  # type: ignore[attr-defined]
    elif str(path) not in module.__path__:  # type: ignore[attr-defined]
        module.__path__.insert(0, str(path))  # type: ignore[attr-defined]
    return module


def _load_module(fullname: str, path: Path) -> ModuleType:
    cached = sys.modules.get(fullname)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(fullname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {fullname} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    if path.name == "srmamba.py":
        source = path.read_text(encoding="utf-8")
        source = source.replace("out = self.out_proj(y_b + y_f)", "out = self.out_proj(y_b + y)")
        source = source.replace(
            "x = self.act(self.conv1d_b(x_b)[..., :seqlen])",
            "x_b = self.act(self.conv1d_b(x_b)[..., :seqlen])",
        )
        exec(compile(source, str(path), "exec"), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def _load_reference_mamba_class(class_name: str):
    if not _MAMBAMIL_SSM_ROOT.exists():
        raise ImportError(f"MambaMIL reference mamba_ssm not found: {_MAMBAMIL_SSM_ROOT}")

    _ensure_package("mamba", _MAMBAMIL_SSM_ROOT.parent)
    _ensure_package("mamba.mamba_ssm", _MAMBAMIL_SSM_ROOT)
    _ensure_package("mamba.mamba_ssm.ops", _MAMBAMIL_SSM_ROOT / "ops")
    _ensure_package("mamba.mamba_ssm.modules", _MAMBAMIL_SSM_ROOT / "modules")
    _load_module(
        "mamba.mamba_ssm.ops.selective_scan_interface",
        _MAMBAMIL_SSM_ROOT / "ops" / "selective_scan_interface.py",
    )
    module_name = class_name.lower()
    if class_name == "BiMamba":
        module_name = "bimamba"
    elif class_name == "SRMamba":
        module_name = "srmamba"
    module = _load_module(
        f"mamba.mamba_ssm.modules.{module_name}",
        _MAMBAMIL_SSM_ROOT / "modules" / f"{module_name}.py",
    )
    # The bundled SR/Bi-Mamba code targets an older causal_conv1d API.
    module.causal_conv1d_fn = None
    return getattr(module, class_name)


SRMamba = _load_reference_mamba_class("SRMamba")
BiMamba = _load_reference_mamba_class("BiMamba")


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class MambaMIL(nn.Module):
    def __init__(self, in_dim, n_classes, dropout, act, survival = False, layer=2, rate=10, type="SRMamba"):
        super(MambaMIL, self).__init__()
        self._fc1 = [nn.Linear(in_dim, 512)]
        if act.lower() == 'relu':
            self._fc1 += [nn.ReLU()]
        elif act.lower() == 'gelu':
            self._fc1 += [nn.GELU()]
        if dropout:
            self._fc1 += [nn.Dropout(dropout)]

        self._fc1 = nn.Sequential(*self._fc1)
        self.norm = nn.LayerNorm(512)
        self.layers = nn.ModuleList()
        self.survival = survival

        if type == "SRMamba":
            for _ in range(layer):
                self.layers.append(
                    nn.Sequential(
                        nn.LayerNorm(512),
	                        SRMamba(
	                            d_model=512,
	                            d_state=16,
	                            d_conv=4,
	                            expand=2,
	                            use_fast_path=False,
	                        ),
                        )
                )
        elif type == "Mamba":
            for _ in range(layer):
	                self.layers.append(
	                    nn.Sequential(
	                        nn.LayerNorm(512),
	                        Mamba(
	                            d_model=512,
	                            d_state=16,
	                            d_conv=4,
	                            expand=2,
	                            use_fast_path=False,
	                        ),
	                        )
	                )
        elif type == "BiMamba":
            for _ in range(layer):
                self.layers.append(
                    nn.Sequential(
                        nn.LayerNorm(512),
	                        BiMamba(
	                            d_model=512,
	                            d_state=16,
	                            d_conv=4,
	                            expand=2,
	                            use_fast_path=False,
	                        ),
                        )
                )
        else:
            raise NotImplementedError("Mamba [{}] is not implemented".format(type))

        self.n_classes = n_classes
        self.abmil_head = ABMILHead(
            input_dim=512,
            num_classes=self.n_classes,
            attn_dim=128,
            gated=False,
            classifier_dropout=dropout if dropout else 0.0,
        )
        self.attention = self.abmil_head.aggregator
        self.classifier = self.abmil_head.classifier
        self.rate = rate
        self.type = type

        self.apply(initialize_weights)

    def forward_features(self, x):
        if len(x.shape) == 2:
            x = x.expand(1, -1, -1)
        h = x.float()  # [B, n, 1024]

        h = self._fc1(h)  # [B, n, 256]

        if self.type == "SRMamba":
            for layer in self.layers:
                h_ = h
                h = layer[0](h)
                h = layer[1](h, rate=self.rate)
                h = h + h_
        elif self.type == "Mamba" or self.type == "BiMamba":
            for layer in self.layers:
                h_ = h
                h = layer[0](h)
                h = layer[1](h)
                h = h + h_

        h = self.norm(h)
        return h

    def forward(self, x):
        h = self.forward_features(x)
        logits, attention, pooled, raw_attention = self.abmil_head(h)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=h,
            pooled_feature=pooled,
            survival=self.survival,
            extra={"raw_attention": raw_attention},
        )

    def relocate(self):
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._fc1 = self._fc1.to(device)
        self.layers  = self.layers.to(device)
        self.abmil_head = self.abmil_head.to(device)
        self.norm = self.norm.to(device)


class FourDirectionMambaMIL(nn.Module):
    """Shared-weight four-direction raster MambaMIL.

    The same unidirectional MambaMIL backbone scans LR, RL, TB and BT. Token
    features are mapped back to the original patch order and mean-fused before
    the shared ABMIL head. All four paths participate in end-to-end training.
    """

    def __init__(self, in_dim, n_classes, dropout, act, survival=False, layer=2):
        super().__init__()
        self.backbone = MambaMIL(
            in_dim=in_dim,
            n_classes=n_classes,
            dropout=dropout,
            act=act,
            survival=survival,
            layer=layer,
            type="Mamba",
        )
        self.survival = bool(survival)
        self.n_classes = int(n_classes)
        self.abmil_head = self.backbone.abmil_head
        self.attention = self.backbone.attention
        self.classifier = self.backbone.classifier

    @staticmethod
    def _lexicographic_order(primary: torch.Tensor, secondary: torch.Tensor) -> torch.Tensor:
        """Stable lexicographic order: primary key first, secondary key second."""
        order = torch.argsort(secondary, stable=True)
        return order[torch.argsort(primary[order], stable=True)]

    @classmethod
    def _raster_orders(cls, coords: torch.Tensor) -> list[torch.Tensor]:
        if coords.dim() != 2 or coords.size(1) < 2:
            raise ValueError("FourDirectionMambaMIL requires coords with shape [N,2].")
        x_coord = coords[:, 0]
        y_coord = coords[:, 1]
        raster_lr = cls._lexicographic_order(y_coord, x_coord)
        raster_tb = cls._lexicographic_order(x_coord, y_coord)
        return [raster_lr, torch.flip(raster_lr, dims=[0]), raster_tb, torch.flip(raster_tb, dims=[0])]

    @staticmethod
    def _restore_token_order(features: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        return features[:, inverse, :]

    def forward(self, x: torch.Tensor, coords: torch.Tensor | None = None):
        if x.dim() != 2:
            raise ValueError("FourDirectionMambaMIL expects one bag with x shape [N,D].")
        if coords is None or coords.size(0) != x.size(0):
            raise ValueError("FourDirectionMambaMIL requires one coordinate per patch.")

        restored_features = []
        for order in self._raster_orders(coords):
            ordered_features = self.backbone.forward_features(x[order])
            restored_features.append(self._restore_token_order(ordered_features, order))
        fused_features = torch.stack(restored_features, dim=0).mean(dim=0)

        logits, attention, pooled, raw_attention = self.abmil_head(fused_features)
        return logits_to_mil_tuple(
            logits,
            attention=attention,
            features=fused_features,
            pooled_feature=pooled,
            survival=self.survival,
            extra={
                "raw_attention": raw_attention,
                "direction_mode": "four_direction_raster_shared_weight",
            },
        )

    def relocate(self):
        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
