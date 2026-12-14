"""SRMamba-style PaSS-MIL token backbone with structural ``dt`` modulation.

This module is deliberately only a *token backbone*.  It neither computes the
structural score nor pools slide tokens, so a PaSS-MIL wrapper can retain its
existing StructuralSignalEstimator and ABMIL head unchanged.

The two branches mirror the re-embedding idea used by SRMamba:

* a normal causal Mamba2 scan over ``[B, L, D]``;
* a second scan after treating the 1-D sequence as rows of width ``rate`` and
  transposing the row/column axes.  Its output is inverse-transposed back to
  the original token order before fusion.

Crucially, ``s_i`` is passed as ``modulation_signal`` to :class:`ModulatedMamba2`
in *both* branches.  That module applies ``dt = softplus(raw_dt + bias) *
(1 + alpha * s_i)`` immediately before the selective scan.  There is no
feature-wise gate in this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from models.backbones.modulated_mamba2 import ModulatedMamba2


@dataclass(frozen=True)
class _RateTransposeMeta:
    """Metadata needed to invert one padded rate-transpose re-embedding."""

    original_length: int
    padded_length: int
    rate: int


class PaSSSRMamba(nn.Module):
    """Two-branch, rate-transposed Mamba2 backbone for PaSS-MIL tokens.

    Parameters
    ----------
    d_model:
        Token feature dimension ``D``.
    rate:
        Width used by the SRMamba-style re-embedding.  If ``L`` is not a
        multiple of ``rate``, zero-valued tokens and zero structural scores are
        appended only for the transposed branch and removed afterwards.
    fusion:
        ``"mean"`` (default) keeps the scale of one Mamba block; ``"sum"``
        reproduces the additive two-branch fusion convention more literally.
    enable_modulation:
        Default forward behaviour.  It is provided for a clean estimator-off
        ablation.  The normal/default path requires ``s_i`` and injects it into
        Mamba ``dt`` in both branches.

    The explicitly exposed Mamba hyperparameters are intentionally aligned with
    :class:`models.backbones.modulated_mamba2.ModulatedMamba2`. Remaining Mamba2 options
    (for example ``rmsnorm`` or ``dt_limit``) may be supplied through
    ``**mamba_kwargs``.
    """

    def __init__(
        self,
        d_model: int,
        *,
        rate: int = 10,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 256,
        alpha_init: float = 0.1,
        modulation_clamp: Tuple[float, float] = (0.1, 10.0),
        fusion: str = "mean",
        enable_modulation: bool = True,
        **mamba_kwargs: Any,
    ) -> None:
        super().__init__()

        if int(d_model) <= 0:
            raise ValueError("d_model must be a positive integer.")
        if int(rate) <= 0:
            raise ValueError("rate must be a positive integer.")
        if str(fusion).lower() not in {"mean", "sum"}:
            raise ValueError('fusion must be either "mean" or "sum".')

        self.d_model = int(d_model)
        self.rate = int(rate)
        self.fusion = str(fusion).lower()
        self.enable_modulation = bool(enable_modulation)

        mamba_cfg: Dict[str, Any] = {
            "d_state": int(d_state),
            "d_conv": int(d_conv),
            "expand": int(expand),
            "headdim": int(headdim),
            "ngroups": int(ngroups),
            "chunk_size": int(chunk_size),
            **mamba_kwargs,
        }
        modulation_cfg = {
            "alpha_init": float(alpha_init),
            "modulation_clamp": modulation_clamp,
        }

        # Independent branch parameters match the original SRMamba convention.
        # Both blocks receive exactly the aligned score field below, so the
        # estimator affects selective-scan dt rather than merely token features.
        self.mamba_main = ModulatedMamba2(
            d_model=self.d_model,
            **modulation_cfg,
            **mamba_cfg,
        )
        self.mamba_transpose = ModulatedMamba2(
            d_model=self.d_model,
            **modulation_cfg,
            **mamba_cfg,
        )
        self.last_modulation_stats: Dict[str, Dict[str, float]] = {}

    @property
    def learnable_alpha(self) -> nn.Parameter:
        """Canonical alpha exposed for the existing PaSS training logger.

        The two SR branches keep independent parameters.  Returning the main
        branch preserves the historical ``model.mamba_fwd.learnable_alpha``
        logging contract; branch-specific values remain available from the
        module state dict.
        """
        return self.mamba_main.learnable_alpha

    @staticmethod
    def _validate_inputs(x_seq: Tensor, s_i: Optional[Tensor], use_modulation: bool) -> Optional[Tensor]:
        if x_seq.dim() != 3:
            raise ValueError("x_seq must have shape [B, L, D].")
        if x_seq.size(-1) <= 0:
            raise ValueError("x_seq feature dimension D must be positive.")

        if not use_modulation:
            # An estimator-off ablation may omit scores entirely.
            return None
        if s_i is None:
            raise ValueError("Aligned s_i with shape [B, L, 1] is required when modulation is enabled.")

        if s_i.dim() == 2:
            # Accept [B, L] as a convenience, while canonicalizing to [B,L,1].
            s_i = s_i.unsqueeze(-1)
        if s_i.dim() != 3 or s_i.size(-1) != 1:
            raise ValueError("s_i must have shape [B, L, 1] (or convenience shape [B, L]).")
        if s_i.shape[:2] != x_seq.shape[:2]:
            raise ValueError("s_i must be aligned with x_seq along both B and L.")
        return s_i

    @staticmethod
    def _rate_transpose(
        x_seq: Tensor,
        s_i: Optional[Tensor],
        rate: int,
    ) -> Tuple[Tensor, Optional[Tensor], _RateTransposeMeta]:
        """Pad then transpose the implicit ``[rows, rate]`` token grid.

        For an original index ``i = row * rate + col``, the re-embedded index
        is ``col * rows + row``.  The same transformation is applied to scores,
        preserving exact token/score alignment before Mamba dt modulation.
        """
        batch, length, dim = x_seq.shape
        rows = (length + rate - 1) // rate
        padded_length = rows * rate
        pad = padded_length - length

        if pad:
            x_pad = torch.cat(
                [x_seq, x_seq.new_zeros((batch, pad, dim))],
                dim=1,
            )
            if s_i is not None:
                s_pad = torch.cat(
                    [s_i, s_i.new_zeros((batch, pad, 1))],
                    dim=1,
                )
            else:
                s_pad = None
        else:
            x_pad, s_pad = x_seq, s_i

        x_transposed = x_pad.reshape(batch, rows, rate, dim).transpose(1, 2).reshape(batch, padded_length, dim)
        s_transposed = (
            None
            if s_pad is None
            else s_pad.reshape(batch, rows, rate, 1).transpose(1, 2).reshape(batch, padded_length, 1)
        )
        return x_transposed, s_transposed, _RateTransposeMeta(
            original_length=length,
            padded_length=padded_length,
            rate=rate,
        )

    @staticmethod
    def _undo_rate_transpose(y_transposed: Tensor, meta: _RateTransposeMeta) -> Tensor:
        """Inverse of :meth:`_rate_transpose`, then discard padded tokens."""
        if y_transposed.dim() != 3:
            raise ValueError("y_transposed must have shape [B, L_padded, D].")
        if y_transposed.size(1) != meta.padded_length:
            raise ValueError("y_transposed length does not match rate-transpose metadata.")

        batch, _, dim = y_transposed.shape
        rows = meta.padded_length // meta.rate
        y_original_padded = (
            y_transposed.reshape(batch, meta.rate, rows, dim)
            .transpose(1, 2)
            .reshape(batch, meta.padded_length, dim)
        )
        return y_original_padded[:, : meta.original_length]

    @staticmethod
    def _branch_stats(module: ModulatedMamba2) -> Dict[str, float]:
        raw = module.last_modulation_stats
        if not isinstance(raw, dict):
            return {}
        return {str(key): float(value) for key, value in raw.items() if value is not None}

    @staticmethod
    def _rate_transposed_valid_mask(x_seq: Tensor, rate: int) -> Tensor:
        """Return ``[B, L_padded, 1]`` validity after rate transposition."""
        valid = torch.ones(
            (x_seq.size(0), x_seq.size(1), 1),
            device=x_seq.device,
            dtype=torch.bool,
        )
        valid_transposed, _, _ = PaSSSRMamba._rate_transpose(valid, None, rate)
        return valid_transposed

    @staticmethod
    def _valid_rate_transpose_stats(
        module: ModulatedMamba2,
        s_transposed: Optional[Tensor],
        valid_mask: Tensor,
        target_dtype: torch.dtype,
    ) -> Dict[str, float]:
        """Summarize only real tokens, excluding zero-padding used for reorder."""
        if s_transposed is None:
            return {}
        with torch.no_grad():
            factor = module._compute_modulation_factor(
                s_transposed.to(dtype=target_dtype),
                target_dtype=target_dtype,
            )
            valid_factor = factor[valid_mask.expand_as(factor)]
            return module._summarize_modulation_factor(valid_factor)

    def forward(
        self,
        x_seq: Tensor,
        s_i: Optional[Tensor] = None,
        *,
        enable_modulation: Optional[bool] = None,
        return_details: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Any]]]:
        """Encode a token sequence and return features in the original order.

        ``s_i`` must already follow the same sequence order as ``x_seq``.  With
        the default ``enable_modulation=True``, it is passed directly to each
        :class:`ModulatedMamba2` as ``modulation_signal``; the latter modifies
        the Mamba selective scan's ``dt`` before recurrence computation.
        """
        use_modulation = self.enable_modulation if enable_modulation is None else bool(enable_modulation)
        s_i = self._validate_inputs(x_seq, s_i, use_modulation)
        if x_seq.size(-1) != self.d_model:
            raise ValueError(
                f"x_seq last dimension ({x_seq.size(-1)}) does not match d_model ({self.d_model})."
            )

        # Main scan: score field is injected into dt by ModulatedMamba2.
        main_signal = s_i if use_modulation else None
        y_main = self.mamba_main(x_seq, modulation_signal=main_signal)

        # SRMamba-style transposed scan: transform x and score field together,
        # scan, then restore the output to the original token ordering.
        x_transposed, s_transposed, meta = self._rate_transpose(x_seq, main_signal, self.rate)
        y_transposed = self.mamba_transpose(x_transposed, modulation_signal=s_transposed)
        y_transposed_restored = self._undo_rate_transpose(y_transposed, meta)

        if self.fusion == "mean":
            y = 0.5 * (y_main + y_transposed_restored)
        else:
            y = y_main + y_transposed_restored

        rate_transpose_all_stats = self._branch_stats(self.mamba_transpose)
        if use_modulation and s_transposed is not None:
            valid_mask = self._rate_transposed_valid_mask(x_seq, self.rate)
            rate_transpose_stats = self._valid_rate_transpose_stats(
                self.mamba_transpose,
                s_transposed,
                valid_mask,
                target_dtype=y_transposed.dtype,
            )
        else:
            rate_transpose_stats = {}
        self.last_modulation_stats = {
            "main": self._branch_stats(self.mamba_main),
            # Canonical transposed-branch summary excludes temporary padding.
            "rate_transpose": rate_transpose_stats,
            # Retain raw module output as a diagnostic for padding-sensitive code.
            "rate_transpose_including_padding": rate_transpose_all_stats,
        }
        if not return_details:
            return y

        details: Dict[str, Any] = {
            "rate": self.rate,
            "fusion": self.fusion,
            "modulation_enabled": use_modulation,
            "main_features": y_main,
            "rate_transpose_features": y_transposed_restored,
            "modulation_stats": dict(self.last_modulation_stats),
        }
        return y, details


# A descriptive alias makes integration sites self-documenting while retaining
# the short class name above for configuration-driven construction.
PaSSSRMambaBackbone = PaSSSRMamba


__all__ = ["PaSSSRMamba", "PaSSSRMambaBackbone"]
