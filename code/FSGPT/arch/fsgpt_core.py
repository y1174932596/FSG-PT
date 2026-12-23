"""FSG-PT v1.0.0 core modules (Framelet-Sparse-Periodic-Gated Pre-Training).

Clean standalone extraction of the frozen v1.0 architecture verified on PEMS03/04/07/08
(historical archive tag: ``model/fsg-pt-v1.0-r07-archive`` @ commit ``12d9504``).

All submodule attribute names and tensor layouts match ``R7CV3SPAFrameletCore`` and
``R07CachedGraphWaveNetCore`` (256-channel conflict gate) 1:1 so existing Exp 025-028
checkpoints load directly with ``strict=True`` and produce bit-exact outputs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from basicts.models.DoP.arch.core import (
    GraphWaveNet,
    _strip_pretrain_state_dict_prefixes,
)

MODEL_ID = "FSG-PT"
MODEL_FULL_NAME = "Framelet-Sparse-Periodic-Gated Pre-Training"
MODEL_VERSION = "v1.0.0"
SOURCE_ARCHIVE_COMMIT = "12d9504"
SOURCE_ARCHIVE_TAG = "model/fsg-pt-v1.0-r07-archive"


# =============================================================================
# 1. Mathematical Helpers (Fast Haar Graph Framelet, Positional Encoding, Anchors)
# =============================================================================

def cheb_approx(func, n: int = 2) -> np.ndarray:
    """Compute Chebyshev approximation coefficients on [0, pi]."""
    quad_points = 500
    c = np.zeros(n, dtype=np.float64)
    a = np.pi / 2.0
    x = np.linspace(0.0, np.pi, quad_points)
    for k in range(1, n + 1):
        y = np.cos((k - 1) * x) * func(a * (np.cos(x) + 1.0))
        c[k - 1] = 2.0 / np.pi * np.trapz(y, x)
    return c.astype(np.float32)


def compute_norm_adj_and_haar_coeffs(
    adj_mx: np.ndarray, s: float = 2.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute symmetric normalized adjacency A_norm [N, N] and Haar tight Framelet coeffs."""
    adj = np.asarray(adj_mx, dtype=np.float64)
    adj = 0.5 * (adj + adj.T)
    deg = adj.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0.0, np.power(np.maximum(deg, 1e-12), -0.5), 0.0)
    a_norm = (d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]).astype(np.float32)

    d1 = lambda x: np.cos(x / 2.0)
    d2 = lambda x: np.sin(x / 2.0)
    approx = np.stack([cheb_approx(d1, 2), cheb_approx(d2, 2)], axis=0).astype(np.float64)
    a = np.pi / 2.0

    def poly_mul_t1(p: np.ndarray, scale: float) -> np.ndarray:
        c0 = scale - 1.0
        c1 = -scale
        out = np.zeros(len(p) + 1, dtype=np.float64)
        out[:-1] += c0 * p
        out[1:] += c1 * p
        return out

    p_id = np.array([1.0], dtype=np.float64)
    j1 = np.log(2.0 / np.pi) / np.log(s)
    sc1 = (s ** (-j1)) / a
    t1_l1 = poly_mul_t1(p_id, sc1)
    w_l1 = np.pad(0.5 * approx[0, 0] * p_id, (0, 1)) + approx[0, 1] * t1_l1
    w_h1 = np.pad(0.5 * approx[1, 0] * p_id, (0, 1)) + approx[1, 1] * t1_l1
    coeffs_lev1 = np.stack([w_l1, w_h1], axis=0).astype(np.float32)

    j2 = np.log(2.0 / np.pi) / np.log(s) + 1.0
    sc2_1 = (s ** (-j2)) / a
    sc2_2 = (s ** (-j2 + 1)) / a
    t1_2a = poly_mul_t1(p_id, sc2_1)
    low_2a = np.pad(0.5 * approx[0, 0] * p_id, (0, 1)) + approx[0, 1] * t1_2a
    high_2a = np.pad(0.5 * approx[1, 0] * p_id, (0, 1)) + approx[1, 1] * t1_2a
    t1_2b = poly_mul_t1(low_2a, sc2_2)
    low_2b = np.pad(0.5 * approx[0, 0] * low_2a, (0, 1)) + approx[0, 1] * t1_2b
    high_2b = np.pad(0.5 * approx[1, 0] * low_2a, (0, 1)) + approx[1, 1] * t1_2b
    high_2a_pad = np.pad(high_2a, (0, 1))
    coeffs_lev2 = np.stack([low_2b, high_2b, high_2a_pad], axis=0).astype(np.float32)

    return torch.from_numpy(a_norm), torch.from_numpy(coeffs_lev1), torch.from_numpy(coeffs_lev2)


def apply_haar_framelet_fast(
    x_n_m: torch.Tensor,
    a_norm: torch.Tensor,
    coeffs: torch.Tensor,
) -> List[torch.Tensor]:
    """Fast Graph Haar Framelet expansion via minimal sequential A_norm @ X matmuls."""
    order = coeffs.shape[1] - 1
    basis = [x_n_m]
    cur = x_n_m
    for _ in range(order):
        cur = torch.mm(a_norm, cur)
        basis.append(cur)

    bands = []
    for k in range(coeffs.shape[0]):
        acc = coeffs[k, 0] * basis[0]
        for j in range(1, order + 1):
            c = coeffs[k, j]
            if c != 0.0:
                acc = acc + c * basis[j]
        bands.append(acc)
    return bands


def build_sinusoidal_pe_1d(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0).unsqueeze(0)


def resolve_adaptive_anchors(num_patches: int, anchors: Optional[Tuple[int, ...]] = None) -> Tuple[int, ...]:
    """Select strictly causal sparse periodic attention anchors based on patch count P."""
    if anchors is not None:
        raw = anchors
    elif num_patches >= 168:
        raw = (0, 1, 2, 3, 4, 23, 24, 47, 48, 71, 143, 167)
    else:
        raw = (0, 1, 2, 3, 4, 11, 12, 23, 24, 35, 36, 47, 48, 59, 60, 71)
    return tuple(a for a in raw if a < num_patches)


def compute_rep_reg_loss(
    h: torch.Tensor,
    std_target: float = 0.7,
    tail_patches: int = 24,
) -> torch.Tensor:
    """Dimensionless VICReg-style variance-hinge + off-diagonal correlation^2 anti-collapse loss."""
    p_len = h.shape[2]
    t_p = min(p_len, max(1, int(tail_patches)))
    z = h[:, :, -t_p:, :].float().reshape(-1, h.shape[-1])
    if z.shape[0] < 4:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    var = z.var(dim=0, unbiased=False)
    std = torch.sqrt(var + 1e-4)
    var_loss = F.relu(float(std_target) - std).pow(2).mean()
    z_norm = z / std.unsqueeze(0)
    corr = (z_norm.T @ z_norm) / float(z_norm.shape[0])
    d = corr.shape[0]
    off_diag = corr.pow(2).sum() - corr.diagonal().pow(2).sum()
    corr_loss = off_diag / float(max(1, d * (d - 1)))
    return var_loss + corr_loss


def compute_representation_rank_stats(h_last: torch.Tensor) -> Dict[str, float]:
    """Measure SVD effective rank, PC1 variance share, top-2 channel energy, and kurtosis of H_P''."""
    x = h_last.detach().float().reshape(-1, h_last.shape[-1])
    if x.shape[0] < 4:
        return {"effective_rank": 0.0, "pc1_var_pct": 0.0, "top2_ch_energy_pct": 0.0, "kurtosis": 0.0}
    if x.shape[0] > 8192:
        step = max(1, x.shape[0] // 8192)
        x = x[::step]
    xc = x - x.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(xc)
    p = sv.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    pc1_pct = float(p[0].item() * 100.0)
    ch_e = x.pow(2).sum(dim=0)
    top2_pct = float(ch_e.topk(min(2, ch_e.numel())).values.sum().item() / ch_e.sum().clamp_min(1e-12).item() * 100.0)
    x_std = x.std().clamp_min(1e-6)
    kurt = float((((x - x.mean()) / x_std) ** 4).mean().item())
    return {
        "effective_rank": round(eff_rank, 3),
        "pc1_var_pct": round(pc1_pct, 2),
        "top2_ch_energy_pct": round(top2_pct, 2),
        "kurtosis": round(kurt, 2),
    }


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-4)))


class PhaseCSiLU(nn.Module):
    """Phase-preserving complex SiLU: SiLU(|z|) * z / (|z| + eps)."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, zr: torch.Tensor, zi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mag = torch.sqrt(zr * zr + zi * zi + self.eps)
        scale = F.silu(mag) / mag
        return zr * scale, zi * scale


# =============================================================================
# 2. FSG-PT Stage-1 Building Blocks (Framelet Stem, Haar Mix, SPA, Dual-Domain Head)
# =============================================================================

class PatchSpectralFrameletStem(nn.Module):
    """Node-agnostic patch-local rFFT + Haar Graph Framelet + Raw Patch Bypass + small-scale PE."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        patch_size: int = 12,
        d_model: int = 96,
        lev: int = 1,
        steps_per_day: int = 288,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.num_freqs = self.patch_size // 2 + 1
        self.d_model = int(d_model)
        self.lev = int(lev)
        self.steps_per_day = int(steps_per_day)

        a_norm, c1, c2 = compute_norm_adj_and_haar_coeffs(adj_mx)
        self.register_buffer("a_norm", a_norm)
        coeffs = c1 if self.lev == 1 else c2
        self.register_buffer("haar_coeffs", coeffs)
        self.num_bands = coeffs.shape[0]

        # Node-shared complex phase-shift filter (zero per-node parameters -> cross-city transfer)
        self.band_theta = nn.Parameter(torch.zeros(self.num_bands, self.num_freqs, 1))
        self.node_gain = nn.Parameter(torch.ones(self.num_bands, self.num_freqs, 1))

        self.csilu = PhaseCSiLU()
        in_dim = self.num_bands * self.num_freqs * 2 + self.patch_size
        self.proj = nn.Sequential(
            nn.Linear(in_dim, self.d_model),
            nn.SiLU(),
        )
        self.tod_pe = nn.Embedding(self.steps_per_day, self.d_model)
        self.dow_pe = nn.Embedding(7, self.d_model)
        nn.init.normal_(self.tod_pe.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.dow_pe.weight, mean=0.0, std=0.02)
        self.post_norm = nn.LayerNorm(self.d_model)
        self.register_buffer("sin_pe", build_sinusoidal_pe_1d(1024, self.d_model))

    def forward(self, history_data: torch.Tensor) -> torch.Tensor:
        b, t_len, n, _ = history_data.shape
        p = t_len // self.patch_size

        flow_p = history_data[:, :, :, 0].view(b, p, self.patch_size, n)
        spec = torch.fft.rfft(flow_p.float(), n=self.patch_size, dim=2, norm="ortho")
        xr = spec.real.to(dtype=history_data.dtype)
        xi = spec.imag.to(dtype=history_data.dtype)

        a_norm = self.a_norm.to(dtype=history_data.dtype)
        coeffs = self.haar_coeffs.to(dtype=history_data.dtype)
        m_dim = b * p * self.num_freqs
        xr_n = xr.permute(3, 0, 1, 2).contiguous().view(n, m_dim)
        xi_n = xi.permute(3, 0, 1, 2).contiguous().view(n, m_dim)
        bands_ri = apply_haar_framelet_fast(torch.cat([xr_n, xi_n], dim=1), a_norm, coeffs)
        bands_r = [bk[:, :m_dim] for bk in bands_ri]
        bands_i = [bk[:, m_dim:] for bk in bands_ri]
        pr = torch.stack(bands_r, dim=0).view(self.num_bands, n, b, p, self.num_freqs).permute(2, 3, 0, 4, 1)
        pi = torch.stack(bands_i, dim=0).view(self.num_bands, n, b, p, self.num_freqs).permute(2, 3, 0, 4, 1)

        theta = self.band_theta.to(dtype=pr.dtype)
        gain = self.node_gain.to(dtype=pr.dtype)
        fr = gain * torch.cos(theta)
        fi = gain * (-torch.sin(theta))
        yr = pr * fr - pi * fi
        yi = pr * fi + pi * fr

        yr, yi = self.csilu(yr, yi)
        feat_spec = torch.cat([yr, yi], dim=2).permute(0, 4, 1, 2, 3).contiguous().view(b, n, p, -1)
        feat_time = flow_p.permute(0, 3, 1, 2).contiguous()
        h = self.proj(torch.cat([feat_spec, feat_time], dim=-1))

        tod = history_data[:, :: self.patch_size, :, 1].permute(0, 2, 1)
        dow = history_data[:, :: self.patch_size, :, 2].permute(0, 2, 1)
        tod_idx = (tod * self.steps_per_day).round().long().clamp(0, self.steps_per_day - 1)
        dow_idx = dow.long().clamp(0, 6)
        sin_p = self.sin_pe[:, :, :p, :].to(dtype=h.dtype)
        return self.post_norm(h + self.tod_pe(tod_idx) + self.dow_pe(dow_idx) + 0.1 * sin_p)


class SpatialFrameletMix(nn.Module):
    """Node-agnostic minimal-matmul Haar Graph Framelet spatial mixing layer."""

    def __init__(self, adj_mx: np.ndarray, d_model: int = 96, lev: int = 1, dropout: float = 0.1):
        super().__init__()
        a_norm, c1, c2 = compute_norm_adj_and_haar_coeffs(adj_mx)
        self.register_buffer("a_norm", a_norm)
        coeffs = c1 if lev == 1 else c2
        self.register_buffer("haar_coeffs", coeffs)
        self.num_bands = coeffs.shape[0]
        self.band_weights = nn.Parameter(torch.ones(self.num_bands, 1, 1, d_model) / self.num_bands)
        self.in_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, p, d = x.shape
        h = F.silu(self.in_proj(x))
        h_n = h.permute(1, 0, 2, 3).contiguous().view(n, b * p * d)
        bands = apply_haar_framelet_fast(h_n, self.a_norm.to(dtype=x.dtype), self.haar_coeffs.to(dtype=x.dtype))
        agg = 0.0
        for k, bk in enumerate(bands):
            prop = bk.view(n, b, p, d).permute(1, 0, 2, 3)
            agg = agg + prop * self.band_weights[k].to(dtype=x.dtype)
        return self.norm(x + self.drop(self.out_proj(agg)))


class SpectralTimeNextPatchHead(nn.Module):
    """Dual-domain (FP32 irFFT + time linear) Next-Patch Prediction head."""

    def __init__(self, out_dim: int = 96, patch_size: int = 12):
        super().__init__()
        self.patch_size = int(patch_size)
        self.num_freqs = self.patch_size // 2 + 1
        self.spec_head = nn.Linear(out_dim, self.num_freqs * 2)
        self.time_head = nn.Linear(out_dim, self.patch_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y_time = self.time_head(h).float()
        raw_spec = self.spec_head(h).float()
        sr, si = raw_spec.chunk(2, dim=-1)
        y_spec = torch.fft.irfft(torch.complex(sr, si), n=self.patch_size, dim=-1, norm="ortho")
        return y_spec + y_time


class CausalSparsePeriodicAttentionLayer(nn.Module):
    """Strictly causal Sparse Periodic Attention (SPA) with bias-free Cosine QK-Norm and Pre-LN."""

    def __init__(
        self,
        d_model: int = 96,
        nhead: int = 4,
        anchors: Tuple[int, ...] = (0, 1, 2, 3, 4, 23, 24, 47, 48, 71, 143, 167),
        ffn_mult: int = 2,
        dropout: float = 0.1,
        max_logit_scale: float = 20.0,
        max_rel_bias: float = 15.0,
        mask_unsupervised_last_anchor: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.anchors = tuple(anchors)
        self.num_anchors = len(self.anchors)
        self.max_lag = max(self.anchors)
        self.max_logit_scale = float(max_logit_scale)
        self.max_rel_bias = float(max_rel_bias)
        self.mask_unsupervised_last_anchor = bool(mask_unsupervised_last_anchor)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.logit_scale = nn.Parameter(torch.full((1, self.nhead, 1, 1), math.log(10.0)))
        self.rel_bias = nn.Parameter(torch.zeros(1, self.nhead, 1, self.num_anchors))
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * ffn_mult, self.d_model),
        )
        self.norm2 = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(dropout)
        self.record_diagnostics = False
        self.last_final_attn: Optional[List[float]] = None

    def get_clamped_logit_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(min=0.0, max=math.log(self.max_logit_scale)).exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, p, d = x.shape
        bn = b * n
        x_norm = self.norm1(x)
        qkv = self.qkv(x_norm.reshape(bn, p, d)).view(bn, p, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale_val = self.get_clamped_logit_scale()
        q = (F.normalize(q.float(), dim=-1, eps=1e-6) * scale_val.float()).to(dtype=q.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype=k.dtype)
        rel_bias = self.rel_bias.clamp(-self.max_rel_bias, self.max_rel_bias)

        # PIT-D11 guard: mask lag == p - 1 (active only on unsupervised tail patch p-1)
        # while keeping rel_bias parameter shape fixed for strict=True checkpoint parity.
        eff_lag_limit = max(1, p - 1) if self.mask_unsupervised_last_anchor else p

        if p <= 256:
            attn_bias = torch.full((1, self.nhead, p, p), float("-inf"), device=x.device, dtype=q.dtype)
            for m_idx, lag in enumerate(self.anchors):
                if lag < eff_lag_limit:
                    rows = torch.arange(lag, p, device=x.device)
                    cols = rows - lag
                    attn_bias[:, :, rows, cols] = rel_bias[:, :, 0, m_idx : m_idx + 1].to(dtype=q.dtype)
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias,
                dropout_p=self.drop.p if self.training else 0.0,
                is_causal=False,
                scale=1.0,
            )
            if self.record_diagnostics and not self.training:
                with torch.no_grad():
                    q_last = q[:, :, -1, :].float()
                    l_vals = []
                    for m_idx, lag in enumerate(self.anchors):
                        if lag < eff_lag_limit:
                            k_pos = k[:, :, p - 1 - lag, :].float()
                            sc = (q_last * k_pos).sum(dim=-1) + rel_bias[:, :, 0, m_idx].float()
                        else:
                            sc = torch.full((bn, self.nhead), -1e4, device=x.device, dtype=torch.float32)
                        l_vals.append(sc)
                    p_last = F.softmax(torch.stack(l_vals, dim=-1), dim=-1)
                    self.last_final_attn = [
                        round(float(p_last[..., m].mean().item()), 4) for m in range(self.num_anchors)
                    ]
        else:
            k_pad = F.pad(k, (0, 0, self.max_lag, 0))
            v_pad = F.pad(v, (0, 0, self.max_lag, 0))
            p_idx = torch.arange(p, device=x.device)
            logits_list = []
            for m_idx, lag in enumerate(self.anchors):
                if lag < eff_lag_limit:
                    k_sl = k_pad[:, :, self.max_lag - lag : self.max_lag - lag + p, :]
                    l_m = (q * k_sl).sum(dim=-1) + rel_bias[:, :, :, m_idx].to(dtype=q.dtype)
                    if lag > 0:
                        l_m = l_m.masked_fill((p_idx < lag).view(1, 1, p), -1e4)
                else:
                    l_m = torch.full((bn, self.nhead, p), -1e4, device=x.device, dtype=q.dtype)
                logits_list.append(l_m)
            probs = F.softmax(torch.stack(logits_list, dim=-1).float(), dim=-1).to(dtype=v.dtype)
            if self.record_diagnostics and not self.training:
                with torch.no_grad():
                    self.last_final_attn = [
                        round(float(probs[:, :, -1, m].mean().item()), 4) for m in range(self.num_anchors)
                    ]
            probs_drop = F.dropout(probs, p=self.drop.p, training=self.training)
            ctx = torch.zeros_like(q)
            for m_idx, lag in enumerate(self.anchors):
                if lag < eff_lag_limit:
                    v_sl = v_pad[:, :, self.max_lag - lag : self.max_lag - lag + p, :]
                    ctx = ctx + probs_drop[..., m_idx : m_idx + 1] * v_sl

        ctx = ctx.transpose(1, 2).contiguous().view(b, n, p, d)
        attn_out = self.out_proj(ctx)
        h = x + self.drop(attn_out)
        return h + self.drop(self.ffn(self.norm2(h)))


# =============================================================================
# 3. FSG-PT Stage-1 Pretrain Core & Stage-2 Conflict-Aware Fusion Core
# =============================================================================

class FSGPTPretrainCore(nn.Module):
    """FSG-PT v1.0.0 Stage-1 causal autoregressive encoder & Next-Patch Predictor.

    Default v1.0 architecture (``num_spa_layers=3``, 306K params):
    PatchSpectralFrameletStem -> SPA1 -> HaarMix1 -> SPA2 -> HaarMix2 -> SPA3
    -> Affine-Free LayerNorm -> SpectralTimeNextPatchHead.
    """

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __init__(
        self,
        adj_mx: np.ndarray,
        patch_size: int = 12,
        d_model: int = 96,
        out_dim: int = 96,
        lev: int = 1,
        dropout: float = 0.1,
        used_length: int = 2016,
        anchors: Optional[Tuple[int, ...]] = None,
        steps_per_day: int = 288,
        num_spa_layers: int = 3,
        head_dropout: float = 0.1,
        mask_unsupervised_last_anchor: bool = True,
        mode: str = "pre-train",
    ):
        super().__init__()
        if mode not in ("pre-train", "forecasting"):
            raise ValueError(f"Invalid mode: {mode!r}; expected 'pre-train' or 'forecasting'")
        self.patch_size = int(patch_size)
        self.used_length = int(used_length)
        self.mode = mode

        num_patches = max(1, self.used_length // self.patch_size)
        self.anchors = resolve_adaptive_anchors(num_patches, anchors)
        self.num_spa_layers = max(1, int(num_spa_layers))
        self.mask_unsupervised_last_anchor = bool(mask_unsupervised_last_anchor)

        self.stem = PatchSpectralFrameletStem(
            adj_mx=adj_mx,
            patch_size=self.patch_size,
            d_model=d_model,
            lev=lev,
            steps_per_day=steps_per_day,
        )
        self.spa_layers = nn.ModuleList(
            [
                CausalSparsePeriodicAttentionLayer(
                    d_model=d_model,
                    nhead=4,
                    anchors=self.anchors,
                    dropout=dropout,
                    mask_unsupervised_last_anchor=self.mask_unsupervised_last_anchor,
                )
                for _ in range(self.num_spa_layers)
            ]
        )
        self.spatial_layers = nn.ModuleList(
            [
                SpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
                for _ in range(max(1, self.num_spa_layers - 1))
            ]
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, out_dim),
            nn.LayerNorm(out_dim, elementwise_affine=False),
        )
        self.head_drop = nn.Dropout(float(head_dropout))
        self.predictor = SpectralTimeNextPatchHead(out_dim, self.patch_size)

    def _slice_history(self, history_data: torch.Tensor) -> torch.Tensor:
        if history_data.shape[1] > self.used_length:
            return history_data[:, -self.used_length :, :, :]
        return history_data

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        h = self.stem(history_data)
        for idx, spa in enumerate(self.spa_layers):
            h = spa(h)
            if idx < len(self.spatial_layers):
                h = self.spatial_layers[idx](h)
        return self.out_proj(h)

    def encode(self, history_data: torch.Tensor) -> torch.Tensor:
        return self._encode_impl(self._slice_history(history_data))

    def predict_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.head_drop(h))

    def forward(self, history_data: torch.Tensor):
        sliced = self._slice_history(history_data)
        h = self._encode_impl(sliced)
        if self.mode == "pre-train":
            pred = self.predict_from_hidden(h)[:, :, :-1, :]
            b, n, pm1, ps = pred.shape
            pred_flat = pred.reshape(b, n, pm1 * ps).transpose(1, 2)
            label_flat = sliced[:, self.patch_size :, :, 0]
            return pred_flat, label_flat
        return h

    def get_diagnostics(self) -> Dict[str, Any]:
        diag: Dict[str, Any] = {
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "model": "FSGPTPretrainCore",
            "anchors": list(self.anchors),
            "num_spa_layers": self.num_spa_layers,
            "mask_unsupervised_last_anchor": self.mask_unsupervised_last_anchor,
            "band_theta_rad": self.stem.band_theta.detach().float().squeeze(-1).cpu().tolist(),
            "band_gain": self.stem.node_gain.detach().float().squeeze(-1).cpu().tolist(),
            "tod_pe_l2_mean": round(float(self.stem.tod_pe.weight.detach().float().norm(dim=-1).mean().item()), 4),
            "dow_pe_l2_mean": round(float(self.stem.dow_pe.weight.detach().float().norm(dim=-1).mean().item()), 4),
        }
        for idx, spa in enumerate(self.spa_layers):
            diag[f"spa{idx + 1}_final_weights"] = spa.last_final_attn
            diag[f"spa{idx + 1}_logit_scale"] = [
                round(float(x), 4) for x in spa.get_clamped_logit_scale().detach().view(-1).cpu().tolist()
            ]
        return diag


def load_fsgpt_stage1_state_dict(
    core: FSGPTPretrainCore,
    ckpt_path: Union[str, Path],
    *,
    allow_cross_city: bool = False,
) -> Dict[str, Any]:
    """Load a Stage-1 checkpoint (both FSG-PT and historical R07 v1.0) into ``FSGPTPretrainCore``.

    When ``allow_cross_city=False`` (default), enforces ``strict=True`` across all tensors.
    When ``allow_cross_city=True``, strips only static road-graph ``*.a_norm`` buffers so a
    node-agnostic source-city checkpoint (e.g., PEMS07) transfers zero-shot to a target city
    while still verifying every learned parameter and remaining buffer strictly.
    """
    ckpt = torch.load(str(Path(ckpt_path).resolve()), map_location="cpu")
    raw_sd = ckpt.get("model_state_dict", ckpt)
    cleaned_sd = _strip_pretrain_state_dict_prefixes(raw_sd)

    if not allow_cross_city:
        core.load_state_dict(cleaned_sd, strict=True)
        return {"strict": True, "cross_city": False, "skipped_buffers": []}

    skipped = [k for k in list(cleaned_sd.keys()) if k.endswith(".a_norm")]
    filtered_sd = {k: v for k, v in cleaned_sd.items() if not k.endswith(".a_norm")}
    incompatible = core.load_state_dict(filtered_sd, strict=False)
    bad_missing = [k for k in incompatible.missing_keys if not k.endswith(".a_norm")]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Cross-city Stage-1 load failed strict parameter check: "
            f"missing={bad_missing}, unexpected={incompatible.unexpected_keys}"
        )
    return {"strict": False, "cross_city": True, "skipped_buffers": sorted(skipped)}


class ConflictAwareFusionGate(nn.Module):
    """Node-agnostic 256-channel monotonic deadzone conflict gate (FSG-PT v1.0.0).

    Computes strictly causal 5-10 min boundary discrepancy between observed past short flow
    (t-2, t-1) and each long-range prior's opening steps (t, t+1), driving per-channel
    deadzone exponential decay g_b in (0, 1] for both history (his) and weekly periodic (per).
    """

    def __init__(
        self,
        channels: int = 256,
        init_tau_node: float = 0.35,
        init_tau_city: float = 0.25,
        init_alpha_node: float = 1.0,
        init_alpha_city: float = 1.5,
        min_tau: float = 0.05,
    ):
        super().__init__()
        self.channels = int(channels)
        self.min_tau = float(min_tau)

        tau_n_raw = _inv_softplus(max(init_tau_node - self.min_tau, 1e-3))
        tau_c_raw = _inv_softplus(max(init_tau_city - self.min_tau, 1e-3))
        alp_n_raw = _inv_softplus(init_alpha_node)
        alp_c_raw = _inv_softplus(init_alpha_city)
        shape = (1, self.channels, 1, 1)

        self.his_tau_node = nn.Parameter(torch.full(shape, tau_n_raw))
        self.his_tau_city = nn.Parameter(torch.full(shape, tau_c_raw))
        self.his_alpha_node = nn.Parameter(torch.full(shape, alp_n_raw))
        self.his_alpha_city = nn.Parameter(torch.full(shape, alp_c_raw))

        self.per_tau_node = nn.Parameter(torch.full(shape, tau_n_raw))
        self.per_tau_city = nn.Parameter(torch.full(shape, tau_c_raw))
        self.per_alpha_node = nn.Parameter(torch.full(shape, alp_n_raw))
        self.per_alpha_city = nn.Parameter(torch.full(shape, alp_c_raw))

    def _boundary_discrepancy(
        self,
        short_flow: torch.Tensor,
        prior_flow: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute node-level and city-mean causal 5-10 min boundary conflict [B, 1, N, 1]."""
        x_last = short_flow[:, -1, :]
        p_first = prior_flow[:, 0, :]
        d1 = (x_last - p_first).abs()
        if short_flow.shape[1] >= 2 and prior_flow.shape[1] >= 2:
            x_end2 = short_flow[:, -2:, :].mean(dim=1)
            p_beg2 = prior_flow[:, :2, :].mean(dim=1)
            d2 = (x_end2 - p_beg2).abs()
            d_node = 0.5 * (d1 + d2)
        else:
            d_node = d1
        if valid_mask is not None:
            vm = valid_mask.bool().view(-1, 1)
            d_node = torch.where(vm, d_node, torch.zeros_like(d_node))
        d_city = d_node.mean(dim=1, keepdim=True).expand_as(d_node)
        return d_node.unsqueeze(1).unsqueeze(-1), d_city.unsqueeze(1).unsqueeze(-1)

    def _branch_gate(
        self,
        d_node: torch.Tensor,
        d_city: torch.Tensor,
        tau_node_raw: torch.Tensor,
        tau_city_raw: torch.Tensor,
        alpha_node_raw: torch.Tensor,
        alpha_city_raw: torch.Tensor,
    ) -> torch.Tensor:
        tau_n = self.min_tau + F.softplus(tau_node_raw)
        tau_c = self.min_tau + F.softplus(tau_city_raw)
        alp_n = F.softplus(alpha_node_raw)
        alp_c = F.softplus(alpha_city_raw)
        excess = alp_n * F.relu(d_node - tau_n) + alp_c * F.relu(d_city - tau_c)
        return torch.exp(-excess.clamp(max=20.0))

    def get_effective_params(self) -> Dict[str, float]:
        """Return mean effective positive (tau, alpha) thresholds and slopes."""
        with torch.no_grad():
            items = {
                "his_tau_node": self.min_tau + F.softplus(self.his_tau_node.float()),
                "his_tau_city": self.min_tau + F.softplus(self.his_tau_city.float()),
                "his_alpha_node": F.softplus(self.his_alpha_node.float()),
                "his_alpha_city": F.softplus(self.his_alpha_city.float()),
                "per_tau_node": self.min_tau + F.softplus(self.per_tau_node.float()),
                "per_tau_city": self.min_tau + F.softplus(self.per_tau_city.float()),
                "per_alpha_node": F.softplus(self.per_alpha_node.float()),
                "per_alpha_city": F.softplus(self.per_alpha_city.float()),
            }
            return {k: round(float(v.mean().item()), 4) for k, v in items.items()}

    def compute_gates(
        self,
        short_flow: torch.Tensor,
        periodic_flow: torch.Tensor,
        his_prior: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(his_gate, per_gate)`` each of shape ``[B, C, N, 1]`` in ``(0, 1]``."""
        sf = short_flow.detach().float()
        pf = periodic_flow.detach().float()
        d_per_n, d_per_c = self._boundary_discrepancy(sf, pf, long_inputs_valid)
        per_gate = self._branch_gate(
            d_per_n,
            d_per_c,
            self.per_tau_node,
            self.per_tau_city,
            self.per_alpha_node,
            self.per_alpha_city,
        )
        if his_prior is not None:
            hp = his_prior.detach().float()
            d_his_n, d_his_c = self._boundary_discrepancy(sf, hp, long_inputs_valid)
            his_gate = self._branch_gate(
                d_his_n,
                d_his_c,
                self.his_tau_node,
                self.his_tau_city,
                self.his_alpha_node,
                self.his_alpha_city,
            )
        else:
            his_gate = torch.ones_like(per_gate)
        return his_gate, per_gate


class FSGPTCachedGraphWaveNetCore(nn.Module):
    """Unmodified GraphWaveNet Stage-2 backend fused with FSG-PT H_P'', weekly prior, and Conflict Gate."""

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __init__(
        self,
        backend_args: Dict[str, Any],
        hidden_feature_dropout: float = 0.0,
        hidden_modality_dropout: float = 0.0,
        hidden_noise_std: float = 0.0,
        hidden_mult_noise_std: float = 0.0,
        use_conflict_gate: bool = True,
        conflict_aug_prob: float = 0.15,
        conflict_aug_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3),
    ):
        super().__init__()
        self.hidden_feature_dropout = float(hidden_feature_dropout)
        self.hidden_modality_dropout = float(hidden_modality_dropout)
        self.hidden_noise_std = float(hidden_noise_std)
        self.hidden_mult_noise_std = float(hidden_mult_noise_std)
        self.use_conflict_gate = bool(use_conflict_gate)
        self.conflict_aug_prob = float(conflict_aug_prob)
        mix = tuple(float(x) for x in conflict_aug_mix)
        if len(mix) != 3 or any(x < 0.0 for x in mix) or sum(mix) <= 0.0:
            raise ValueError(f"conflict_aug_mix must be 3 non-negative floats with positive sum, got {conflict_aug_mix}")
        s_mix = sum(mix)
        self.conflict_aug_mix = (mix[0] / s_mix, mix[1] / s_mix, mix[2] / s_mix)
        if not (0.0 <= self.hidden_feature_dropout < 1.0):
            raise ValueError(f"hidden_feature_dropout must be in [0, 1), got {self.hidden_feature_dropout}")
        if not (0.0 <= self.hidden_modality_dropout < 1.0):
            raise ValueError(f"hidden_modality_dropout must be in [0, 1), got {self.hidden_modality_dropout}")
        if self.hidden_noise_std < 0.0:
            raise ValueError(f"hidden_noise_std must be >= 0, got {self.hidden_noise_std}")
        if self.hidden_mult_noise_std < 0.0:
            raise ValueError(f"hidden_mult_noise_std must be >= 0, got {self.hidden_mult_noise_std}")
        if not (0.0 <= self.conflict_aug_prob <= 1.0):
            raise ValueError(f"conflict_aug_prob must be in [0, 1], got {self.conflict_aug_prob}")

        self.backend = GraphWaveNet(**backend_args)
        if self.use_conflict_gate:
            skip_ch = int(backend_args.get("skip_channels", 256))
            self.conflict_gate = ConflictAwareFusionGate(channels=skip_ch)
        else:
            self.conflict_gate = None

    def _regularize_hidden(self, cached_hidden: torch.Tensor) -> torch.Tensor:
        h = cached_hidden
        if not self.training:
            return h
        if self.hidden_modality_dropout > 0.0:
            keep = (
                torch.rand((h.shape[0], 1, 1), device=h.device) >= self.hidden_modality_dropout
            ).to(dtype=h.dtype)
            h = h * keep
        if self.hidden_feature_dropout > 0.0:
            h = F.dropout(h, p=self.hidden_feature_dropout, training=True)
        if self.hidden_mult_noise_std > 0.0:
            h = h * (1.0 + torch.randn_like(h) * self.hidden_mult_noise_std)
        if self.hidden_noise_std > 0.0:
            tok_rms = h.detach().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            h = h + torch.randn_like(h) * (self.hidden_noise_std * tok_rms)
        return h

    def _augment_regime_conflict(
        self,
        cached_hidden: torch.Tensor,
        periodic_flow: torch.Tensor,
        his_prior: Optional[torch.Tensor],
        long_inputs_valid: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """In-batch full-swap regime mismatch augmentation during training (40% joint / 30% per / 30% his)."""
        if not self.training or self.conflict_aug_prob <= 0.0 or cached_hidden.shape[0] < 2:
            return cached_hidden, periodic_flow, his_prior
        b = cached_hidden.shape[0]
        dev = cached_hidden.device
        shift = int(torch.randint(1, b, (1,), device=dev).item())
        u = torch.rand((b,), device=dev)
        p_tot = self.conflict_aug_prob
        w_joint, w_per, _w_his = self.conflict_aug_mix
        p_joint = p_tot * w_joint
        p_per = p_tot * w_per
        swap_his = (u < p_joint) | ((u >= p_joint + p_per) & (u < p_tot))
        swap_per = u < (p_joint + p_per)
        if long_inputs_valid is not None:
            lv = long_inputs_valid.bool()
            can_swap = lv & torch.roll(lv, shifts=shift, dims=0)
            swap_his = swap_his & can_swap
            swap_per = swap_per & can_swap

        h_out = cached_hidden
        hp_out = his_prior
        pf_out = periodic_flow
        if swap_his.any():
            m_h = swap_his.view(b, 1, 1)
            h_out = torch.where(m_h, torch.roll(cached_hidden, shifts=shift, dims=0), cached_hidden)
            if his_prior is not None:
                hp_out = torch.where(m_h, torch.roll(his_prior, shifts=shift, dims=0), his_prior)
        if swap_per.any():
            m_p = swap_per.view(b, 1, 1)
            pf_out = torch.where(m_p, torch.roll(periodic_flow, shifts=shift, dims=0), periodic_flow)
        return h_out, pf_out, hp_out

    def forward(
        self,
        short_3ch: torch.Tensor,
        cached_hidden: torch.Tensor,
        periodic_flow: torch.Tensor,
        his_prior: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_in, pf_in, hp_in = self._augment_regime_conflict(
            cached_hidden, periodic_flow, his_prior, long_inputs_valid
        )
        hidden_reg = self._regularize_hidden(h_in)
        his_gate, per_gate = None, None
        if self.conflict_gate is not None:
            his_gate, per_gate = self.conflict_gate.compute_gates(
                short_flow=short_3ch[:, :, :, 0],
                periodic_flow=pf_in,
                his_prior=hp_in,
                long_inputs_valid=long_inputs_valid,
            )
        y = self.backend(
            short_3ch,
            hidden_states=hidden_reg,
            periodic=pf_in.unsqueeze(-1),
            his_gate=his_gate,
            per_gate=per_gate,
        )
        return y.transpose(1, 2)
