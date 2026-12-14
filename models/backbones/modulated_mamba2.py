#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Token-wise structural modulation for the installed ``mamba_ssm`` Mamba2.

This module subclasses the Apache-2.0 Mamba2 implementation from
``state-spaces/mamba`` and modifies only the time-step input. It is not a
replacement for the upstream unmodulated path. With an aligned scalar
structural signal ``s_i`` the selective-scan time step is

``Delta_i = softplus(dt_i + dt_bias) * clamp(1 + alpha * s_i, min, max)``.

``s_i`` has shape ``[B, L, 1]`` (or an equivalent accepted view) and must be
in the same sequence order as the token input. The linear bounded factor is
used instead of an exponential gate to keep time-step scales stable. When no
signal is supplied, the upstream fused Mamba2 path is used unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from einops import rearrange

from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None


class ModulatedMamba2(Mamba2):
    """Mamba2 with optional, aligned token-wise ``Delta t`` modulation."""

    def __init__(
        self,
        d_model: int,
        alpha_init: float = 0.1,
        modulation_clamp: Tuple[float, float] = (0.1, 10.0),
        **kwargs,
    ):
        super().__init__(d_model=d_model, **kwargs)

        if modulation_clamp[0] <= 0 or modulation_clamp[1] <= 0 or modulation_clamp[0] >= modulation_clamp[1]:
            raise ValueError("modulation_clamp must satisfy 0 < min < max.")

        self.learnable_alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.modulation_clamp_min = float(modulation_clamp[0])
        self.modulation_clamp_max = float(modulation_clamp[1])
        self.last_modulation_stats: Optional[Dict[str, float]] = None

    # Signal views are normalized here so the selective-scan kernel receives
    # one unambiguous [B, L, 1 or H] tensor on the same device and dtype as dt.

    def _prepare_modulation_signal(
        self,
        modulation_signal: Optional[torch.Tensor],
        batch: int,
        seqlen: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if modulation_signal is None:
            return None
        sig = modulation_signal.to(device=device, dtype=dtype)
        if sig.dim() == 1:
            if sig.numel() == seqlen and batch == 1:
                sig = sig.view(1, seqlen, 1)
            elif sig.numel() == batch * seqlen:
                sig = sig.view(batch, seqlen, 1)
            else:
                raise ValueError("1D modulation_signal length must be L or B*L.")
        elif sig.dim() == 2:
            if sig.shape == (batch, seqlen):
                sig = sig.unsqueeze(-1)
            elif sig.shape == (seqlen, 1) and batch == 1:
                sig = sig.unsqueeze(0)
            elif sig.shape == (seqlen, self.nheads) and batch == 1:
                sig = sig.unsqueeze(0)
            elif sig.shape == (batch * seqlen, 1):
                sig = sig.view(batch, seqlen, 1)
            elif sig.shape == (batch * seqlen, self.nheads):
                sig = sig.view(batch, seqlen, self.nheads)
            else:
                raise ValueError("2D modulation_signal has an unsupported shape.")
        elif sig.dim() == 3:
            if sig.shape[0] != batch or sig.shape[1] != seqlen:
                raise ValueError("3D modulation_signal must align with [B, L].")
        else:
            raise ValueError("modulation_signal must be a 1D, 2D, or 3D tensor.")
        if sig.size(-1) not in (1, self.nheads):
            raise ValueError("modulation_signal final dimension must be 1 or nheads.")
        return sig

    def _compute_modulation_factor(self, modulation_signal: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        # The estimator sigmoid bounds s_i to [0, 1]. Clamping is still needed
        # because alpha is trainable and may move factor values outside the
        # explicitly configured stability interval.
        alpha = self.learnable_alpha.to(dtype=target_dtype)
        modulation = 1.0 + alpha * modulation_signal
        modulation = torch.clamp(modulation, min=self.modulation_clamp_min, max=self.modulation_clamp_max)
        return modulation

    def _summarize_modulation_factor(self, modulation_factor: torch.Tensor) -> Dict[str, float]:
        with torch.no_grad():
            mod = modulation_factor.detach()
            total_count = int(mod.numel())
            if total_count == 0:
                return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0,
                        "clamp_min_count": 0, "clamp_max_count": 0}
            tol = 1e-8
            return {
                "count": total_count,
                "mean": float(mod.mean().item()),
                "min": float(mod.min().item()),
                "max": float(mod.max().item()),
                "clamp_min_count": int((mod <= (self.modulation_clamp_min + tol)).sum().item()),
                "clamp_max_count": int((mod >= (self.modulation_clamp_max - tol)).sum().item()),
            }

    def forward(
        self,
        u: Tensor,
        seqlen: Optional[int] = None,
        seq_idx: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        inference_params: Optional[Any] = None,
        modulation_signal: Optional[torch.Tensor] = None,
    ):
        seqlen_og = seqlen
        self.last_modulation_stats = None
        if seqlen is None:
            batch, seqlen, dim = u.shape
        else:
            batch_seqlen, dim = u.shape
            batch = batch_seqlen // seqlen

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                step_modulation = self._prepare_modulation_signal(
                    modulation_signal, batch=batch, seqlen=1,
                    dtype=u.dtype, device=u.device,
                )
                out, _, _ = self.step(u, conv_state, ssm_state, modulation_signal=step_modulation)
                return out

        zxbcdt = self.in_proj(u)
        if seqlen_og is not None:
            zxbcdt = rearrange(zxbcdt, "(b l) d -> b l d", l=seqlen)

        A = -torch.exp(self.A_log.float())
        dt_limit_kwargs = {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)

        # Preserve the upstream fused path exactly when structural modulation is off.
        if self.use_mem_eff_path and inference_params is None and modulation_signal is None:
            out = mamba_split_conv1d_scan_combined(
                zxbcdt,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.dt_bias,
                A,
                D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
                chunk_size=self.chunk_size,
                seq_idx=seq_idx,
                activation=self.activation,
                rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
                rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
                outproj_weight=self.out_proj.weight,
                outproj_bias=self.out_proj.bias,
                headdim=None if self.D_has_hdim else self.headdim,
                ngroups=self.ngroups,
                norm_before_gate=self.norm_before_gate,
                **dt_limit_kwargs,
            )
            if seqlen_og is not None:
                out = rearrange(out, "b l d -> (b l) d")
        else:
            # The explicit path is required only when a structural signal is supplied.
            d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
            z0, x0, z, xBC, dt = torch.split(
                zxbcdt,
                [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
                dim=-1,
            )

            # The optional causal-conv CUDA extension requires the batch and
            # sequence strides to be multiples of eight.  That is not true
            # for every valid PaSS-MIL bag length (notably the padded
            # rate-transposed SR branch), so select the native Conv1d path
            # before invoking the extension rather than failing at runtime.
            xBC_channels_first = xBC.transpose(1, 2)
            use_causal_extension = (
                causal_conv1d_fn is not None
                and xBC_channels_first.is_cuda
                and xBC_channels_first.stride(0) % 8 == 0
                and xBC_channels_first.stride(2) % 8 == 0
            )
            if not use_causal_extension:
                xBC = self.act(
                    self.conv1d(xBC_channels_first).transpose(1, 2)[:, :-(self.d_conv - 1)]
                )
            else:
                xBC = causal_conv1d_fn(
                    xBC_channels_first,
                    rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=seq_idx,
                ).transpose(1, 2)

            x, B, C = torch.split(
                xBC,
                [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
                dim=-1,
            )

            dt_bias_for_scan = self.dt_bias
            dt_softplus_for_scan = True
            modulation = self._prepare_modulation_signal(
                modulation_signal, batch=batch, seqlen=seqlen,
                dtype=dt.dtype, device=dt.device,
            )
            if modulation is not None:
                dt_base = F.softplus(dt + self.dt_bias.to(dtype=dt.dtype))
                modulation_factor = self._compute_modulation_factor(modulation, target_dtype=dt_base.dtype)
                self.last_modulation_stats = self._summarize_modulation_factor(modulation_factor)
                dt = dt_base * modulation_factor
                dt_bias_for_scan = None
                dt_softplus_for_scan = False

            y = mamba_chunk_scan_combined(
                rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
                dt,
                A,
                rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
                rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
                chunk_size=self.chunk_size,
                D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
                z=rearrange(z, "b l (h p) -> b l h p", p=self.headdim) if not self.rmsnorm else None,
                dt_bias=dt_bias_for_scan,
                dt_softplus=dt_softplus_for_scan,
                seq_idx=seq_idx,
                cu_seqlens=cu_seqlens,
                **dt_limit_kwargs,
            )
            y = rearrange(y, "b l h p -> b l (h p)")
            if self.rmsnorm:
                y = self.norm(y, z)
            if d_mlp > 0:
                y = torch.cat([F.silu(z0) * x0, y], dim=-1)
            if seqlen_og is not None:
                y = rearrange(y, "b l d -> (b l) d")
            out = self.out_proj(y)

        return out
