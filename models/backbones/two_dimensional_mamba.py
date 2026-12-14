"""PaSSMIL-compatible, structurally modulated 2D Mamba token backbone.

This module is deliberately independent from :mod:`models.baselines.mamba_mil_2d` and
from the model registry.  The latter is an external 2DMambaMIL baseline whose
public ``forward`` owns both projection and MIL pooling; using it inside
PaSSMIL would bypass the StructuralSignalEstimator/estimator path.  In contrast, this
file only consumes already aligned token features and the estimator signal::

    x_seq: [B, L, D]
    s_i:   [B, L, 1]
    coords:[L, 2]  (in the *same token order* as x_seq)

and returns ``[B, L, D]``.  Its 2D state update follows the compact-grid
idea used by 2DMamba: each spatial cell receives information from its left and
upper neighbours. See ``third_party/LICENSES.md`` for the optional upstream
source boundary. Crucially, the estimator
signal changes the selective-scan delta directly:

    delta = softplus(dt) * clamp(1 + alpha * s_i_grid)

Empty/padded grid cells always receive a zero signal.  The implementation is
pure PyTorch on purpose, so it is portable without a compiled 2D extension.

For very sparse/high-resolution WSI grids, a bounded compact-grid coarsening
is used instead of allocating an enormous dense state tensor.  No token is
dropped: features/signals are mean-pooled into spatial bins and the learned
grid update is lifted back to every original token.  ``last_grid_info`` makes
such coarsening explicit so it cannot be hidden in an experiment report.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def two_d_cuda_kernel_status() -> Dict[str, Any]:
    """Report whether the optional external 2DMamba CUDA kernel is usable.

    The optional source is read from ``PASSMIL_THIRD_PARTY_DIR/2DMamba``.
    Its Python wrapper imports a compiled ``pscan_cuda`` extension. Merely
    finding ``.cu`` files is not enough, therefore this helper explicitly
    checks for a shared library and never silently claims a CUDA 2D kernel is
    active.
    """

    third_party_root = Path(
        os.environ.get("PASSMIL_THIRD_PARTY_DIR", Path(__file__).resolve().parents[2] / "third_party")
    )
    root = third_party_root / "2DMamba"
    source_dir = root / "cuda_kernel" / "src"
    extension_dir = root / "2DMambaMIL" / "models" / "pscan_cuda"
    shared_objects = []
    if extension_dir.exists():
        for suffix in ("*.so", "*.pyd", "*.dll", "*.dylib"):
            shared_objects.extend(extension_dir.rglob(suffix))

    torch_cuda = bool(torch.cuda.is_available())
    compiled = bool(shared_objects)
    if not torch_cuda:
        reason = "torch.cuda.is_available() is false"
    elif not source_dir.exists():
        reason = "external 2DMamba CUDA source directory is absent"
    elif not compiled:
        reason = "external 2DMamba CUDA sources exist but pscan_cuda is not compiled"
    else:
        reason = "compiled extension found; this pure-PyTorch backbone intentionally does not invoke it"

    return {
        "torch_cuda_available": torch_cuda,
        "external_source_available": source_dir.exists(),
        "compiled_extension_available": compiled,
        "compiled_extensions": [str(path) for path in shared_objects],
        "usable_by_this_module": False,
        "reason": reason,
    }


class _RMSNorm(nn.Module):
    """Small dependency-free RMSNorm used by the 2D Mamba residual block."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _inverse_softplus(x: Tensor) -> Tensor:
    """Numerically stable inverse for positive values used to initialise dt."""

    return x + torch.log(-torch.expm1(-x))


def _as_signal(signal: Optional[Tensor], batch: int, length: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Normalise estimator signals to ``[B, L, 1]``."""

    if signal is None:
        return torch.zeros((batch, length, 1), device=device, dtype=dtype)
    sig = signal.to(device=device, dtype=dtype)
    if sig.dim() == 1:
        if batch != 1 or sig.numel() != length:
            raise ValueError("1D s_i is only valid for B=1 and length L.")
        sig = sig.view(1, length, 1)
    elif sig.dim() == 2:
        if sig.shape == (batch, length):
            sig = sig.unsqueeze(-1)
        elif batch == 1 and sig.shape == (length, 1):
            sig = sig.unsqueeze(0)
        else:
            raise ValueError("s_i must be [B,L], [L,1] for B=1, or [B,L,1].")
    elif sig.dim() == 3:
        if sig.shape[0] != batch or sig.shape[1] != length:
            raise ValueError("s_i leading dimensions must match x_seq [B,L,D].")
    else:
        raise ValueError("s_i must be a 1D, 2D, or 3D tensor.")
    if sig.size(-1) != 1:
        raise ValueError("PaSSMIL2DMambaTokenBackbone expects scalar s_i with final dim=1.")
    return sig


class _Modulated2DSelectiveScan(nn.Module):
    """One residual 2D selective-scan mixer.

    The update is intentionally written in pure PyTorch.  It is evaluated by
    anti-diagonals, making all cells on one anti-diagonal parallel while
    retaining the left + upper predecessor dependency of 2DMamba's 2D scan.
    This avoids materialising ``[B,H,W,d_inner,d_state]`` deltaA/BX tensors.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dt_rank: Optional[int],
        alpha_init: float,
        modulation_clamp: Tuple[float, float],
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        if d_state <= 0 or d_conv <= 0 or expand <= 0:
            raise ValueError("d_state, d_conv, and expand must be positive.")
        if modulation_clamp[0] <= 0 or modulation_clamp[0] >= modulation_clamp[1]:
            raise ValueError("modulation_clamp must satisfy 0 < min < max.")

        self.d_model = int(d_model)
        self.d_inner = int(d_model * expand)
        self.d_state = int(d_state)
        self.dt_rank = int(dt_rank or math.ceil(d_model / 16))
        self.modulation_clamp_min = float(modulation_clamp[0])
        self.modulation_clamp_max = float(modulation_clamp[1])

        self.norm = _RMSNorm(d_model, eps=rms_norm_eps)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        # This matches the external 2DMambaMIL code: its short convolution is
        # applied over the flattened compact grid before the 2D state scan.
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.learnable_alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.last_modulation_stats: Dict[str, Any] = {}

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.x_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp_min(1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(_inverse_softplus(dt))

    def _modulation_factor(self, signal_grid: Tensor, enabled: bool, target_dtype: torch.dtype) -> Tensor:
        if not enabled:
            return torch.ones_like(signal_grid, dtype=target_dtype)
        alpha = self.learnable_alpha.to(dtype=target_dtype, device=signal_grid.device)
        factor = 1.0 + alpha * signal_grid.to(dtype=target_dtype)
        return factor.clamp(min=self.modulation_clamp_min, max=self.modulation_clamp_max)

    def _record_stats(self, factor: Tensor, signal_grid: Tensor, valid: Tensor, enabled: bool) -> None:
        with torch.no_grad():
            pad = ~valid
            pad_signal = signal_grid.masked_select(pad)
            valid_factor = factor.masked_select(valid)
            if valid_factor.numel() == 0:
                valid_factor = factor.new_ones((1,))
            self.last_modulation_stats = {
                "enabled": bool(enabled),
                "alpha": float(self.learnable_alpha.detach().float().item()),
                # Report real occupied cells only.  Padding is deliberately
                # audited below but must not dilute the estimator effect toward
                # an identity factor of one in a sparse compact grid.
                "count": int(valid_factor.numel()),
                "mean": float(valid_factor.detach().float().mean().item()),
                "min": float(valid_factor.detach().float().min().item()),
                "max": float(valid_factor.detach().float().max().item()),
                "clamp_min_count": int(
                    (valid_factor <= (self.modulation_clamp_min + 1e-8)).sum().item()
                ),
                "clamp_max_count": int(
                    (valid_factor >= (self.modulation_clamp_max - 1e-8)).sum().item()
                ),
                "valid_cells": int(valid.sum().item()),
                "padded_cells": int(pad.sum().item()),
                "padded_signal_zero_count": int((pad_signal == 0).sum().item()),
                "padded_signal_nonzero_count": int((pad_signal != 0).sum().item()),
            }

    def _scan_2d(self, x: Tensor, delta: Tensor, b_coef: Tensor, c_coef: Tensor) -> Tensor:
        """2D causal selective scan with left/upper state predecessors.

        Args are ``[B,H,W,*]``.  The state follows the compact-grid recurrence
        used in the external repository's sequential fallback:

        ``h[y,x] = Abar * mean(h[y,x-1], h[y-1,x]) + Bbar*x``

        with only the available predecessor at top/left borders.  The
        predecessor mean is the stable two-dimensional counterpart of a 1-D
        causal recurrence: an unnormalised sum has spectral gain close to two
        in an interior cell and overflowed on large WSI grids during
        backpropagation.  Normalising only when both parents exist preserves
        the spatial fusion while keeping the state transition contractive.
        """

        batch, height, width, d_inner = x.shape
        compute_dtype = torch.float32
        x_f = x.to(dtype=compute_dtype)
        delta_f = delta.to(dtype=compute_dtype)
        b_f = b_coef.to(dtype=compute_dtype)
        c_f = c_coef.to(dtype=compute_dtype)
        a = -torch.exp(self.A_log.float()).to(device=x.device)
        d_skip = self.D.float().to(device=x.device)

        state = torch.zeros(
            (batch, height, width, d_inner, self.d_state),
            dtype=compute_dtype,
            device=x.device,
        )
        output = torch.zeros((batch, height, width, d_inner), dtype=compute_dtype, device=x.device)

        # Cells on one anti-diagonal only depend on an earlier anti-diagonal,
        # therefore the loop has H+W-1 steps rather than H*W serial steps.
        for diagonal in range(height + width - 1):
            y_start = max(0, diagonal - (width - 1))
            y_end = min(height - 1, diagonal)
            ys = torch.arange(y_start, y_end + 1, device=x.device)
            xs = diagonal - ys
            count = int(ys.numel())

            delta_d = delta_f[:, ys, xs, :]  # [B,K,E]
            b_d = b_f[:, ys, xs, :]          # [B,K,N]
            c_d = c_f[:, ys, xs, :]          # [B,K,N]
            x_d = x_f[:, ys, xs, :]          # [B,K,E]
            delta_a = torch.exp(delta_d.unsqueeze(-1) * a.view(1, 1, d_inner, self.d_state))
            bx = delta_d.unsqueeze(-1) * b_d.unsqueeze(-2) * x_d.unsqueeze(-1)

            left = torch.zeros(
                (batch, count, d_inner, self.d_state), dtype=compute_dtype, device=x.device
            )
            upper = torch.zeros_like(left)
            has_left = xs > 0
            if bool(has_left.any()):
                left[:, has_left] = state[:, ys[has_left], xs[has_left] - 1]
            has_upper = ys > 0
            if bool(has_upper.any()):
                upper[:, has_upper] = state[:, ys[has_upper] - 1, xs[has_upper]]

            # Interior cells have two spatial parents.  Averaging them avoids
            # an otherwise exponential gain along 2-D paths while retaining
            # both directional contexts.
            parent_count = (has_left.to(dtype=compute_dtype) + has_upper.to(dtype=compute_dtype)).clamp_min(1.0)
            predecessor = (left + upper) / parent_count.view(1, count, 1, 1)

            h = delta_a * predecessor + bx
            y = (h * c_d.unsqueeze(-2)).sum(dim=-1) + d_skip.view(1, 1, d_inner) * x_d
            state[:, ys, xs] = h
            output[:, ys, xs] = y

        return output.to(dtype=x.dtype)

    def forward(self, grid: Tensor, signal_grid: Tensor, valid: Tensor, *, enable_modulation: bool) -> Tensor:
        """Apply one norm -> modulated selective scan -> residual block."""

        if grid.dim() != 4:
            raise ValueError("grid must have shape [B,H,W,D].")
        batch, height, width, _ = grid.shape
        valid_f = valid.to(dtype=grid.dtype)
        h = self.norm(grid)
        xz = self.in_proj(h)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        # Flattening only implements the local convolution, exactly as the
        # reference code does before it restores the HxW grid for the scan.
        x_branch = x_branch.reshape(batch, height * width, self.d_inner).transpose(1, 2)
        x_branch = self.conv1d(x_branch)[..., : height * width].transpose(1, 2)
        x_branch = F.silu(x_branch).reshape(batch, height, width, self.d_inner)
        x_branch = x_branch * valid_f
        z_branch = F.silu(z_branch) * valid_f

        delta_bc = self.x_proj(x_branch)
        delta_raw, b_coef, c_coef = torch.split(
            delta_bc, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        # dt_proj includes its learned bias (as in the external 2DMamba code).
        delta_base = F.softplus(self.dt_proj(delta_raw))
        factor = self._modulation_factor(signal_grid, enable_modulation, delta_base.dtype)
        # This is intentionally the only estimator injection point: direct,
        # token/cell-wise multiplication in the selective-scan delta path.
        delta = delta_base * factor
        self._record_stats(factor, signal_grid, valid, enable_modulation)

        # Empty cells have no feature/B/C drive.  Their s_i is already exactly
        # zero (constructed by the backbone), so the modulation factor is 1.
        b_coef = b_coef * valid_f
        c_coef = c_coef * valid_f
        y = self._scan_2d(x_branch, delta, b_coef, c_coef)
        y = self.out_proj(y * z_branch)
        return grid + y * valid_f


class PaSSMIL2DMambaTokenBackbone(nn.Module):
    """A bounded, estimator-aware 2DMamba backbone for PaSSMIL.

    ``coords`` must have one coordinate per token and must already be ordered
    identically to ``x_seq`` / ``s_i``.  PaSSMIL's wrapper should therefore
    pass ``coords[mamba_idx]`` when it passes ``x[mamba_idx]``.

    Args:
        max_grid_tokens: hard cap on dense 2D cells used by the pure-PyTorch
            scan.  Larger bags are spatially coarsened (not truncated).
        max_grid_side: independent side cap; helps extreme one-dimensional
            coordinate ranges avoid a very long sequential anti-diagonal loop.
        grid_cap_mode: ``"coarsen"`` (default) or ``"error"``.  The latter is
            useful for an exact-small-grid diagnostic.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int = 1,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        alpha_init: float = 0.1,
        modulation_clamp: Tuple[float, float] = (0.1, 10.0),
        rms_norm_eps: float = 1e-5,
        max_grid_tokens: int = 1024,
        max_grid_side: int = 64,
        grid_cap_mode: str = "coarsen",
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_layers <= 0:
            raise ValueError("d_model and n_layers must be positive.")
        if max_grid_tokens <= 0 or max_grid_side <= 0:
            raise ValueError("max_grid_tokens and max_grid_side must be positive.")
        if grid_cap_mode not in {"coarsen", "error"}:
            raise ValueError("grid_cap_mode must be 'coarsen' or 'error'.")

        self.d_model = int(d_model)
        self.max_grid_tokens = int(max_grid_tokens)
        self.max_grid_side = int(max_grid_side)
        self.grid_cap_mode = str(grid_cap_mode)
        self.layers = nn.ModuleList(
            [
                _Modulated2DSelectiveScan(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    alpha_init=alpha_init,
                    modulation_clamp=modulation_clamp,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.last_modulation_stats: Dict[str, Any] = {}
        # ``last_grid_stats`` is intentionally flat and JSON/CSV-friendly for
        # the experiment runner.  ``last_grid_info`` remains an alias for
        # compatibility with early integration code.
        self.last_grid_stats: Dict[str, Any] = {}
        self.last_grid_info: Dict[str, Any] = {}

    @property
    def learnable_alpha(self) -> nn.Parameter:
        """Expose the first 2D layer alpha under PaSS-MIL's logger contract."""
        return self.layers[0].learnable_alpha

    @staticmethod
    def _normalise_coords(coords: Tensor, length: int, device: torch.device) -> Tensor:
        if coords.dim() == 3 and coords.size(0) == 1:
            coords = coords.squeeze(0)
        if coords.dim() != 2 or coords.size(0) != length or coords.size(1) < 2:
            raise ValueError("coords must have shape [L,2] (or [1,L,2]) aligned with x_seq.")
        coords = coords[:, :2].to(device=device, dtype=torch.float32)
        if not bool(torch.isfinite(coords).all()):
            raise ValueError("coords contains non-finite values.")
        return coords

    @staticmethod
    def _rank_coordinates(coords: Tensor) -> Tuple[Tensor, Tensor, int, int]:
        """Replicate the reference compact-grid coordinate ranking convention."""

        if coords.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=coords.device)
            return empty, empty, 0, 0
        # PaSS-MIL graphs usually store normalised positions.  Rounding at 1e-6
        # preserves their discrete patch lattice before unique-value ranking.
        scale = 1_000_000.0 if float(coords.detach().abs().max().item()) <= 1.5 else 1.0
        rounded = torch.round(coords * scale)
        x_values, x_rank = torch.unique(rounded[:, 0], sorted=True, return_inverse=True)
        y_values, y_rank = torch.unique(rounded[:, 1], sorted=True, return_inverse=True)
        return x_rank.long(), y_rank.long(), int(x_values.numel()), int(y_values.numel())

    def _target_shape(self, nx: int, ny: int) -> Tuple[int, int]:
        """Pick a bounded HxW grid while retaining the original aspect ratio."""

        if nx <= 0 or ny <= 0:
            return 0, 0
        cap = min(self.max_grid_tokens, self.max_grid_side * self.max_grid_side, nx * ny)
        max_w = min(nx, self.max_grid_side)
        max_h = min(ny, self.max_grid_side)
        aspect = float(nx) / max(float(ny), 1.0)
        target_w = min(max_w, max(1, int(round(math.sqrt(cap * aspect)))))
        target_h = min(max_h, max(1, cap // target_w))
        # Fill unused capacity without exceeding either cap.  This deterministic
        # loop is tiny (at most max_grid_side iterations) and improves fidelity
        # for strongly rectangular WSIs.
        while target_w < max_w and (target_w + 1) * target_h <= cap:
            target_w += 1
        while target_h < max_h and target_w * (target_h + 1) <= cap:
            target_h += 1
        return target_h, target_w

    def _make_layout(self, coords: Tensor) -> Tuple[Tensor, int, int, Dict[str, Any]]:
        x_rank, y_rank, nx, ny = self._rank_coordinates(coords)
        if x_rank.numel() == 0:
            return x_rank, 0, 0, {"grid_h": 0, "grid_w": 0, "grid_tokens": 0, "coarsened": False}

        exact = (
            nx * ny <= self.max_grid_tokens
            and nx <= self.max_grid_side
            and ny <= self.max_grid_side
        )
        if not exact and self.grid_cap_mode == "error":
            raise RuntimeError(
                f"Dense compact grid {ny}x{nx}={ny * nx} exceeds safe cap "
                f"{self.max_grid_tokens} / side {self.max_grid_side}."
            )
        if exact:
            height, width = ny, nx
            x_bin, y_bin = x_rank, y_rank
        else:
            height, width = self._target_shape(nx, ny)
            # Rank-space binning retains global left/right/up/down geometry and
            # avoids dependence on arbitrary physical coordinate units.
            x_bin = torch.div(x_rank * width, max(nx, 1), rounding_mode="floor").clamp_max(width - 1)
            y_bin = torch.div(y_rank * height, max(ny, 1), rounding_mode="floor").clamp_max(height - 1)

        cell_id = (y_bin * width + x_bin).long()
        used = int(torch.unique(cell_id).numel())
        original_pairs = torch.stack([y_rank, x_rank], dim=1)
        original_occupied = int(torch.unique(original_pairs, dim=0).size(0))
        info = {
            "original_grid_h": int(ny),
            "original_grid_w": int(nx),
            "original_dense_grid_tokens": int(nx * ny),
            "original_occupied_cells": original_occupied,
            "grid_h": int(height),
            "grid_w": int(width),
            "effective_grid_h": int(height),
            "effective_grid_w": int(width),
            "grid_tokens": int(height * width),
            "valid_cells": used,
            "input_tokens": int(coords.size(0)),
            "coarsened": bool(not exact),
            "cap_triggered": bool(not exact),
            "coordinate_unique_x": int(nx),
            "coordinate_unique_y": int(ny),
            "tokens_per_valid_cell": float(coords.size(0)) / max(used, 1),
            # Two collision types are useful in a paper appendix: duplicate
            # raw coordinates and the additional collisions introduced only by
            # safe-cap coarsening.
            "original_coordinate_collisions": int(coords.size(0)) - original_occupied,
            "effective_cell_collisions": int(coords.size(0)) - used,
            "coarsening_collisions": original_occupied - used,
        }
        return cell_id, height, width, info

    @staticmethod
    def _scatter_to_grid(x_seq: Tensor, s_i: Tensor, cell_id: Tensor, height: int, width: int) -> Tuple[Tensor, Tensor, Tensor]:
        """Mean-pool tokens/signals into a compact grid with zero padding."""

        batch, length, dim = x_seq.shape
        n_cells = height * width
        index_feature = cell_id.view(1, length, 1).expand(batch, length, dim)
        index_signal = cell_id.view(1, length, 1).expand(batch, length, 1)
        flat_x = torch.zeros((batch, n_cells, dim), dtype=x_seq.dtype, device=x_seq.device)
        flat_s = torch.zeros((batch, n_cells, 1), dtype=s_i.dtype, device=x_seq.device)
        counts = torch.zeros((batch, n_cells, 1), dtype=x_seq.dtype, device=x_seq.device)
        flat_x.scatter_add_(1, index_feature, x_seq)
        flat_s.scatter_add_(1, index_signal, s_i)
        counts.scatter_add_(1, index_signal, torch.ones_like(s_i, dtype=x_seq.dtype))
        valid = counts > 0
        flat_x = flat_x / counts.clamp_min(1.0)
        flat_s = flat_s / counts.to(dtype=flat_s.dtype).clamp_min(1.0)
        # This line is the padding invariant: no padded cell can receive a
        # non-zero estimator signal, even under unusual input dtypes.
        flat_s = torch.where(valid, flat_s, torch.zeros_like(flat_s))
        return (
            flat_x.view(batch, height, width, dim),
            flat_s.view(batch, height, width, 1),
            valid.view(batch, height, width, 1),
        )

    @staticmethod
    def _lift_from_grid(
        x_seq: Tensor,
        initial_grid: Tensor,
        output_grid: Tensor,
        cell_id: Tensor,
    ) -> Tensor:
        """Lift the grid update back to all original tokens without dropping any."""

        batch, length, dim = x_seq.shape
        initial_flat = initial_grid.reshape(batch, -1, dim)
        output_flat = output_grid.reshape(batch, -1, dim)
        gather_index = cell_id.view(1, length, 1).expand(batch, length, dim)
        grid_update = output_flat.gather(1, gather_index) - initial_flat.gather(1, gather_index)
        # For an exact grid this is precisely output_grid at each occupied cell.
        # For a coarsened grid, retaining x_seq prevents all tokens inside one
        # bin from becoming identical while sharing the learned spatial update.
        return x_seq + grid_update

    def _collect_stats(self, info: Dict[str, Any]) -> None:
        layer_stats = [dict(layer.last_modulation_stats) for layer in self.layers]
        if layer_stats:
            info = dict(info)
            total_count = int(sum(int(row["count"]) for row in layer_stats))
            info["layers"] = layer_stats
            info["enabled"] = bool(layer_stats[0].get("enabled", False))
            info["count"] = total_count
            info["mean"] = float(
                sum(float(row["mean"]) * int(row["count"]) for row in layer_stats) / max(total_count, 1)
            )
            info["min"] = float(min(float(row["min"]) for row in layer_stats))
            info["max"] = float(max(float(row["max"]) for row in layer_stats))
            info["clamp_min_count"] = int(sum(int(row["clamp_min_count"]) for row in layer_stats))
            info["clamp_max_count"] = int(sum(int(row["clamp_max_count"]) for row in layer_stats))
            info["padded_signal_nonzero_count"] = int(
                sum(int(row["padded_signal_nonzero_count"]) for row in layer_stats)
            )
        self.last_grid_stats = {
            key: value for key, value in info.items() if key != "layers"
        }
        self.last_grid_info = dict(self.last_grid_stats)
        self.last_modulation_stats = info

    def forward(
        self,
        x_seq: Tensor,
        s_i: Optional[Tensor],
        coords: Tensor,
        *,
        enable_modulation: bool = True,
    ) -> Tensor:
        """Return estimator-modulated 2D token features with shape ``[B,L,D]``.

        ``enable_modulation=False`` is the estimator-OFF condition: the same
        architecture and 2D scan run, but every delta multiplier is exactly 1.
        """

        if x_seq.dim() != 3:
            raise ValueError("x_seq must have shape [B,L,D].")
        batch, length, dim = x_seq.shape
        if dim != self.d_model:
            raise ValueError(f"Expected x_seq feature dim {self.d_model}, got {dim}.")
        if length == 0:
            self.last_grid_stats = {"grid_h": 0, "grid_w": 0, "grid_tokens": 0, "coarsened": False}
            self.last_grid_info = dict(self.last_grid_stats)
            self.last_modulation_stats = {**self.last_grid_stats, "enabled": bool(enable_modulation), "count": 0}
            return x_seq

        s_i = _as_signal(s_i, batch, length, device=x_seq.device, dtype=x_seq.dtype)
        coords = self._normalise_coords(coords, length, x_seq.device)
        cell_id, height, width, info = self._make_layout(coords)
        initial_grid, signal_grid, valid = self._scatter_to_grid(x_seq, s_i, cell_id, height, width)
        grid = initial_grid
        for layer in self.layers:
            grid = layer(grid, signal_grid, valid, enable_modulation=bool(enable_modulation))
        output = self._lift_from_grid(x_seq, initial_grid, grid, cell_id)
        output = self.out_norm(output)
        self._collect_stats(info)
        return output


@torch.no_grad()
def smoke_test(device: Optional[str] = None) -> Dict[str, Any]:
    """Run a deterministic small-grid forward check for quick integration tests."""

    use_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(7)
    model = PaSSMIL2DMambaTokenBackbone(
        d_model=16,
        n_layers=1,
        d_state=4,
        max_grid_tokens=16,
        max_grid_side=4,
    ).to(use_device).eval()
    x = torch.randn(1, 6, 16, device=use_device)
    s = torch.tensor([[[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]]], device=use_device)
    coords = torch.tensor([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], device=use_device)
    y = model(x, s, coords, enable_modulation=True)
    if tuple(y.shape) != (1, 6, 16) or not bool(torch.isfinite(y).all()):
        raise RuntimeError("PaSSMIL2DMambaTokenBackbone smoke test failed.")
    stats = dict(model.last_modulation_stats)
    if int(stats.get("padded_signal_nonzero_count", -1)) != 0:
        raise RuntimeError("Padded 2D grid cells received a non-zero signal.")
    return {
        "output_shape": tuple(y.shape),
        "device": str(use_device),
        "modulation_stats": stats,
        "cuda_kernel": two_d_cuda_kernel_status(),
    }


__all__ = ["PaSSMIL2DMambaTokenBackbone", "smoke_test", "two_d_cuda_kernel_status"]
