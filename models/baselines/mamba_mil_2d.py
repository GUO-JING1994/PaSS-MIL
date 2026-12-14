"""2DMambaMIL reference-baseline wrapper.

Adapted from the 2DMamba reference implementation. The local wrapper loads an
optional source checkout, adds an AMP-safe padding-token bridge, and uses the
shared ABMIL benchmark head. See ``third_party/LICENSES.md`` for details.
"""

import os

import torch
import numpy as np
import torch.nn as nn
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from models.aggregation.abmil_head import ABMILHead, logits_to_mil_tuple


_THIRD_PARTY_ROOT = Path(
    os.environ.get("PASSMIL_THIRD_PARTY_DIR", Path(__file__).resolve().parents[2] / "third_party")
)
_2DMAMBA_MODELS_ROOT = _THIRD_PARTY_ROOT / "2DMamba" / "2DMambaMIL" / "models"


def _load_external_module(fullname: str, path: Path) -> ModuleType:
    cached = sys.modules.get(fullname)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(fullname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {fullname} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def _load_2dmamba_simple():
    if not _2DMAMBA_MODELS_ROOT.exists():
        raise ImportError(f"2DMambaMIL models directory not found: {_2DMAMBA_MODELS_ROOT}")
    _load_external_module("models.pscan_2d", _2DMAMBA_MODELS_ROOT / "pscan_2d.py")
    _load_external_module("models.pscan", _2DMAMBA_MODELS_ROOT / "pscan.py")
    module = _load_external_module("models.mamba_simple", _2DMAMBA_MODELS_ROOT / "mamba_simple.py")
    _patch_reconstruct_2d_wsi_dtype(module)
    return module.MambaConfig, module.Mamba


def _patch_reconstruct_2d_wsi_dtype(module: ModuleType) -> None:
    """Keep the official 2DMamba implementation, but make its pad grid AMP-safe."""
    original = getattr(module, "reconstruct_2d_wsi", None)
    if original is None or getattr(original, "_passmil_dtype_safe", False):
        return

    def reconstruct_2d_wsi_dtype_safe(feats, coords, max_w, max_h, patch_size, pad_token):
        pad_token = pad_token.to(device=feats.device, dtype=feats.dtype)
        return original(feats, coords, max_w, max_h, patch_size, pad_token)

    reconstruct_2d_wsi_dtype_safe._passmil_dtype_safe = True
    module.reconstruct_2d_wsi = reconstruct_2d_wsi_dtype_safe


SimpleMambaConfig, SimpleMamba = _load_2dmamba_simple()

def split_tensor(data, batch_size):
    num_chk = int(np.ceil(data.shape[0] / batch_size))
    return torch.chunk(data, num_chk, dim=0)

def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

class MambaMIL2D(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self._fc1 = [nn.Linear(args.in_dim, self.args.mambamil_dim)]
        self._fc1 += [nn.GELU()]
        if args.drop_out > 0:
            self._fc1 += [nn.Dropout(args.drop_out)]

        self._fc1 = nn.Sequential(*self._fc1)

        self.norm = nn.LayerNorm(self.args.mambamil_dim)

        self.layers = nn.ModuleList()
        self.patch_encoder_batch_size = args.patch_encoder_batch_size
        config = SimpleMambaConfig(
            d_model = args.mambamil_dim,
            n_layers = args.mambamil_layer,
            d_state = args.mambamil_state_dim,
            inner_layernorms = args.mambamil_inner_layernorms,
            pscan = args.pscan,
            use_cuda = args.cuda_pscan,
            mamba_2d = True if args.model_type == '2DMambaMIL' else False,
            mamba_2d_max_w = args.mamba_2d_max_w,
            mamba_2d_max_h = args.mamba_2d_max_h,
            mamba_2d_pad_token = args.mamba_2d_pad_token,
            mamba_2d_patch_size = args.mamba_2d_patch_size
        )
        self.layers = SimpleMamba(config)
        self.config = config

        self.n_classes = args.n_classes


        self.abmil_head = ABMILHead(
            input_dim=self.args.mambamil_dim,
            num_classes=self.n_classes,
            attn_dim=128,
            gated=False,
            classifier_dropout=args.drop_out if args.drop_out else 0.0,
        )
        self.attention = self.abmil_head.aggregator
        self.classifier = self.abmil_head.classifier
        self.survival = args.survival

        if args.pos_emb_type == 'linear':
            self.pos_embs = nn.Linear(2, args.mambamil_dim)
            self.norm_pe = nn.LayerNorm(args.mambamil_dim)
            self.pos_emb_dropout = nn.Dropout(args.pos_emb_dropout)
        else:
            self.pos_embs = None

        self.apply(initialize_weights)

    def _compact_grid_coords(self, coords: torch.Tensor) -> torch.Tensor:
        coords = coords.to(dtype=torch.float32, device=next(self.parameters()).device)
        if coords.dim() == 3 and coords.size(0) == 1:
            coords = coords.squeeze(0)
        if coords.dim() != 2 or coords.size(1) < 2:
            raise ValueError("2DMambaMIL requires coords with shape [N,2].")

        coords2 = coords[:, :2]
        if coords2.numel() == 0:
            return coords2.long()
        # PaSS-MIL stores normalized coordinates; map unique x/y values to a compact grid.
        rounded = torch.round(coords2 * 1000000.0) if float(coords2.max().item()) <= 1.5 else torch.round(coords2)
        x_vals, x_inv = torch.unique(rounded[:, 0], sorted=True, return_inverse=True)
        y_vals, y_inv = torch.unique(rounded[:, 1], sorted=True, return_inverse=True)
        grid_tokens = int(x_vals.numel() * y_vals.numel())
        padded_w = 1 << (max(1, int(x_vals.numel())) - 1).bit_length()
        padded_h = 1 << (max(1, int(y_vals.numel())) - 1).bit_length()
        padded_grid_tokens = int(padded_w * padded_h)
        if grid_tokens > max(4096, coords2.size(0) * 8) or padded_grid_tokens > 65536:
            # PyTorch pscan pads H/W to powers of two. Avoid 512x512 grids that
            # allocate multi-GB state clones for sparse high-resolution slides.
            n = int(coords2.size(0))
            width = int(np.ceil(np.sqrt(n)))
            seq = torch.arange(n, device=coords.device, dtype=torch.long)
            return torch.stack([seq % width, seq // width], dim=1)
        return torch.stack([x_inv, y_inv], dim=1).long()

    def forward_features(self, x, coords):
        if len(x.shape) == 2:
            x = x.expand(1, -1, -1)   # (1, num_patch, feature_dim)
        h = x.float()  # [1, num_patch, feature_dim]
        coords_grid = self._compact_grid_coords(coords)
        self.config.mamba_2d_patch_size = 1
        self.config.mamba_2d_max_w = int(coords_grid[:, 0].max().item()) if coords_grid.numel() else 0
        self.config.mamba_2d_max_h = int(coords_grid[:, 1].max().item()) if coords_grid.numel() else 0

        h = self._fc1(h)  # [1, num_patch, mamba_dim];   project from feature_dim -> mamba_dim

        # Add Pos_emb
        if self.args.pos_emb_type == 'linear':
            pos_embs = self.pos_embs(coords.float())
            h = h + pos_embs.unsqueeze(0)
            h = self.pos_emb_dropout(h)

        h = self.layers(h, coords_grid, self.pos_embs)

        h = self.norm(h)   # LayerNorm
        if h.dim() == 4:
            h = h[:, coords_grid[:, 1], coords_grid[:, 0], :]
        return h

    def forward(self, x, coords):
        h = self.forward_features(x, coords)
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
