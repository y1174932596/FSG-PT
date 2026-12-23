"""Route-07 Spectral-Framelet Stage-1 Pretrain Cores, DoP_Opt, and Cached GraphWaveNet Core."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from positional_encodings.torch_encodings import PositionalEncoding1D

from .core import GraphWaveNet


# =============================================================================
# 1. Shared Mathematical Helpers (Fast 1-mm / 2-mm Haar Framelets & Causality)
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


def compute_laplacian_pe(adj_mx: np.ndarray, lape_dim: int = 8) -> torch.Tensor:
    """Compute top non-trivial Laplacian eigenvectors [N, lape_dim] (matches DoP)."""
    adj = sp.coo_matrix(adj_mx)
    deg = np.array(adj.sum(1))
    isolated = int(np.sum(np.where(deg, 0, 1)))
    d_inv_sqrt = np.power(deg, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    lap = sp.eye(adj.shape[0]) - adj.dot(sp.diags(d_inv_sqrt)).transpose().dot(sp.diags(d_inv_sqrt)).tocoo()
    eig_val, eig_vec = np.linalg.eig(lap.toarray())
    idx = eig_val.argsort()
    eig_vec = np.real(eig_vec[:, idx])
    return torch.from_numpy(eig_vec[:, isolated + 1 : isolated + 1 + lape_dim]).float()


def gpu_welch_psd_4bins(patch_flow: torch.Tensor) -> torch.Tensor:
    """Exact FP32 GPU replica of scipy.signal.welch(x, fs=1/300, nperseg=6) + linear norm."""
    x = patch_flow.float()
    segs = x.unfold(dimension=-1, size=6, step=3)
    segs = segs - segs.mean(dim=-1, keepdim=True)
    win = torch.hann_window(6, periodic=True, device=x.device, dtype=torch.float32)
    segs = segs * win
    spec = torch.fft.rfft(segs, dim=-1)
    power = spec.real.square() + spec.imag.square()
    one_sided = torch.tensor([1.0, 2.0, 2.0, 1.0], device=x.device, dtype=torch.float32)
    pxx = (power * one_sided).mean(dim=-2)
    pxx_sum = pxx.sum(dim=-1, keepdim=True)
    pxx = torch.where(pxx_sum > 0, pxx / pxx_sum.clamp_min(1e-30), torch.zeros_like(pxx))
    return torch.nan_to_num(pxx, nan=0.0)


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


def resolve_adaptive_target_lags(num_patches: int, target_lags: Optional[Tuple[int, ...]] = None) -> Tuple[int, ...]:
    """Select strictly causal periodic target lags for pyramid tap gate based on P."""
    if target_lags is not None:
        raw = target_lags
    elif num_patches >= 168:
        raw = (23, 47, 71, 167)
    else:
        raw = (11, 23, 35, 47, 59, 71)
    return tuple(lag for lag in raw if lag < num_patches)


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
# 2. DoP_Opt Benchmark (GPU rFFT Welch + PyTorch SDPA)
# =============================================================================

class CausalSDPAEncoderLayer(nn.Module):
    """Hardware-accelerated Transformer layer using PyTorch F.scaled_dot_product_attention."""

    def __init__(self, d_model: int = 96, nhead: int = 4, dim_ffn: int = 384, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.linear1 = nn.Linear(d_model, dim_ffn)
        self.linear2 = nn.Linear(dim_ffn, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn, p, d = x.shape
        qkv = self.qkv(x).view(bn, p, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(bn, p, d)
        x = self.norm1(x + self.drop(self.out_proj(attn)))
        ff = self.linear2(self.drop(F.relu(self.linear1(x))))
        return self.norm2(x + self.drop(ff))


class _BaseR07Stage1Core(nn.Module):
    """Shared base handling used_length slicing and Next-Patch Prediction outputs."""

    def __init__(self, patch_size: int = 12, used_length: int = 2016, mode: str = "pre-train"):
        super().__init__()
        assert mode in ("pre-train", "forecasting"), f"Invalid mode: {mode}"
        self.patch_size = int(patch_size)
        self.used_length = int(used_length)
        self.mode = mode

    def _slice_history(self, history_data: torch.Tensor) -> torch.Tensor:
        if history_data.shape[1] > self.used_length:
            return history_data[:, -self.used_length :, :, :]
        return history_data

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, history_data: torch.Tensor) -> torch.Tensor:
        return self._encode_impl(self._slice_history(history_data))

    def predict_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.predictor(h)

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
        return {"model": self.__class__.__name__}


def compute_rep_reg_loss(
    h: torch.Tensor,
    std_target: float = 0.7,
    tail_patches: int = 24,
) -> torch.Tensor:
    """Dimensionless VICReg-style variance-hinge + off-diagonal correlation^2 anti-collapse loss.

    Operates in FP32 on the tail patches (directly covering H_P'') so all channels stay active
    and non-redundant without dominating the primary forecasting MAE objective.
    """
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


class DoPOptPretrainCore(_BaseR07Stage1Core):
    """GPU-Welch + PyTorch SDPA DoP Stage-1 core matching DoP parameter count."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        patch_size: int = 12,
        d_model: int = 96,
        out_dim: int = 96,
        lev: int = 1,
        dropout: float = 0.1,
        used_length: int = 2016,
        num_heads: int = 4,
        mlp_ratio: int = 4,
        depth_1: int = 2,
        depth_2: int = 2,
        steps_per_day: int = 288,
        mode: str = "pre-train",
        **_unused,
    ):
        super().__init__(patch_size=patch_size, used_length=used_length, mode=mode)
        self.embed_dim = d_model
        self.steps_per_day = steps_per_day

        self.patch_embedding = nn.Conv2d(1, d_model, kernel_size=(patch_size, 1), stride=(patch_size, 1))
        self.dow_pe = nn.Embedding(7, d_model)
        self.tod_pe = nn.Embedding(steps_per_day, d_model)
        self.psd_pe = nn.Embedding(4, d_model)
        self.lape_to_pe = nn.Linear(8, d_model)
        self.register_buffer("lape_vec", compute_laplacian_pe(adj_mx, lape_dim=8))
        self.pe1d = PositionalEncoding1D(d_model)

        self.dec1 = nn.ModuleList(
            [CausalSDPAEncoderLayer(d_model, num_heads, d_model * mlp_ratio, dropout) for _ in range(depth_1)]
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dec2 = nn.ModuleList(
            [CausalSDPAEncoderLayer(d_model, num_heads, d_model * mlp_ratio, dropout) for _ in range(depth_2)]
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.predictor = nn.Linear(d_model, patch_size)

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        b, t_len, n, _ = history_data.shape
        p = t_len // self.patch_size
        flow = history_data[:, :, :, 0].permute(0, 2, 1).contiguous()
        tod = history_data[:, :: self.patch_size, :, 1].permute(0, 2, 1).contiguous()
        dow = history_data[:, :: self.patch_size, :, 2].permute(0, 2, 1).contiguous()

        x_conv = self.patch_embedding(flow.reshape(b * n, 1, t_len, 1))
        patches = x_conv.squeeze(-1).view(b, n, self.embed_dim, p).transpose(-1, -2).contiguous()

        tp_pe = self.pe1d(patches.view(b * n, p, self.embed_dim)).view(b, n, p, self.embed_dim)
        tod_idx = (tod * self.steps_per_day).round().long().clamp(0, self.steps_per_day - 1)
        dow_idx = dow.long().clamp(0, 6)
        tod_pe = self.tod_pe(tod_idx)
        dow_pe = self.dow_pe(dow_idx)

        pxx = gpu_welch_psd_4bins(flow.view(b, n, p, self.patch_size)).to(dtype=patches.dtype)
        psd_pe = torch.matmul(pxx, self.psd_pe.weight.to(dtype=patches.dtype))

        h = patches + tp_pe + tod_pe + dow_pe + psd_pe
        h_seq = (h * math.sqrt(self.embed_dim)).reshape(b * n, p, self.embed_dim)
        for layer in self.dec1:
            h_seq = layer(h_seq)
        h = self.norm1(h_seq.view(b, n, p, self.embed_dim))

        spatial_pe = self.lape_to_pe(self.lape_vec).unsqueeze(0).unsqueeze(2)
        h = h + spatial_pe
        h_seq = (h * math.sqrt(self.embed_dim)).reshape(b * n, p, self.embed_dim)
        for layer in self.dec2:
            h_seq = layer(h_seq)
        return self.norm2(h_seq.view(b, n, p, self.embed_dim))


# =============================================================================
# 3. Core Spectral-Framelet, Pyramid & Sparse Periodic Building Blocks
# =============================================================================

class FastPatchSpectralFrameletStem(nn.Module):
    """Patch-local FP32 rFFT + minimal-matmul Haar Graph Framelet stem."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        patch_size: int = 12,
        d_model: int = 96,
        lev: int = 1,
        steps_per_day: int = 288,
        dual_view_rank: int = 0,
        use_phase_shift: bool = False,
        v3_norm: bool = False,
        node_shared_gain: bool = False,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_freqs = patch_size // 2 + 1
        self.d_model = d_model
        self.lev = lev
        self.steps_per_day = steps_per_day
        self.dual_view_rank = dual_view_rank
        self.use_phase_shift = use_phase_shift
        self.v3_norm = bool(v3_norm)
        self.node_shared_gain = bool(node_shared_gain)

        num_nodes = adj_mx.shape[0]
        a_norm, c1, c2 = compute_norm_adj_and_haar_coeffs(adj_mx)
        self.register_buffer("a_norm", a_norm)
        coeffs = c1 if lev == 1 else c2
        self.register_buffer("haar_coeffs", coeffs)
        self.num_bands = coeffs.shape[0]

        gain_nodes = 1 if self.node_shared_gain else num_nodes
        if use_phase_shift:
            self.band_theta = nn.Parameter(torch.zeros(self.num_bands, self.num_freqs, 1))
            self.node_gain = nn.Parameter(torch.ones(self.num_bands, self.num_freqs, gain_nodes))
        else:
            self.filter_re = nn.Parameter(torch.ones(self.num_bands, self.num_freqs, gain_nodes))
            self.filter_im = nn.Parameter(torch.zeros(self.num_bands, self.num_freqs, gain_nodes))

        if dual_view_rank > 0:
            self.adp_u = nn.Parameter(torch.randn(self.num_freqs, num_nodes, dual_view_rank) * 0.05)
            self.adp_v = nn.Parameter(torch.randn(self.num_freqs, num_nodes, dual_view_rank) * 0.05)
            self.adp_gate = nn.Parameter(torch.zeros(1, 1, self.num_freqs, 1))

        self.csilu = PhaseCSiLU()
        in_dim = self.num_bands * self.num_freqs * 2 + patch_size
        if self.v3_norm:
            # Fix ISSUE-02: keep real-time flow un-squashed, small-scale calendar PE, Post-Add Norm
            self.proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.SiLU(),
            )
            self.tod_pe = nn.Embedding(steps_per_day, d_model)
            self.dow_pe = nn.Embedding(7, d_model)
            nn.init.normal_(self.tod_pe.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.dow_pe.weight, mean=0.0, std=0.02)
            self.post_norm = nn.LayerNorm(d_model)
        else:
            self.proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.tod_pe = nn.Embedding(steps_per_day, d_model)
            self.dow_pe = nn.Embedding(7, d_model)
            self.post_norm = None
        self.register_buffer("sin_pe", build_sinusoidal_pe_1d(1024, d_model))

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

        if self.dual_view_rank > 0:
            x_f = torch.cat([xr, xi], dim=0).permute(2, 0, 1, 3).reshape(self.num_freqs, 2 * b * p, n)
            proj_r = torch.bmm(x_f, self.adp_v.to(dtype=x_f.dtype))
            adp_out = torch.bmm(proj_r, self.adp_u.to(dtype=x_f.dtype).transpose(1, 2))
            adp_r, adp_i = adp_out.view(self.num_freqs, 2, b, p, n).unbind(dim=1)
            adp_r = adp_r.permute(1, 2, 0, 3)
            adp_i = adp_i.permute(1, 2, 0, 3)
            g = torch.tanh(self.adp_gate.to(dtype=xr.dtype))
            pr_0 = (pr[:, :, 0] + g * adp_r).unsqueeze(2)
            pi_0 = (pi[:, :, 0] + g * adp_i).unsqueeze(2)
            pr = torch.cat([pr_0, pr[:, :, 1:]], dim=2) if self.num_bands > 1 else pr_0
            pi = torch.cat([pi_0, pi[:, :, 1:]], dim=2) if self.num_bands > 1 else pi_0

        if self.use_phase_shift:
            theta = self.band_theta.to(dtype=pr.dtype)
            gain = self.node_gain.to(dtype=pr.dtype)
            fr = gain * torch.cos(theta)
            fi = gain * (-torch.sin(theta))
        else:
            fr = self.filter_re.to(dtype=pr.dtype)
            fi = self.filter_im.to(dtype=pr.dtype)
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
        if self.v3_norm:
            return self.post_norm(h + self.tod_pe(tod_idx) + self.dow_pe(dow_idx) + 0.1 * sin_p)
        return h + self.tod_pe(tod_idx) + self.dow_pe(dow_idx) + sin_p


class FastSpatialFrameletMix(nn.Module):
    """Minimal-matmul Haar Framelet spatial mixing block."""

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


class FusedCausalGatedConvBlock(nn.Module):
    """Single-kernel fused depthwise causal gated Conv1d + FFN along P axis."""

    def __init__(self, d_model: int = 96, kernel_size: int = 5, dilation: int = 1, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv_fg = nn.Conv1d(d_model, 2 * d_model, kernel_size=kernel_size, dilation=dilation, groups=d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, p, d = x.shape
        xt = F.pad(x.reshape(b * n, p, d).transpose(1, 2), (self.pad_left, 0))
        f, g = self.conv_fg(xt).chunk(2, dim=1)
        gated = (F.silu(f) * torch.sigmoid(g)).transpose(1, 2).reshape(b, n, p, d)
        return self.norm(x + self.drop(self.ffn(gated)))


class FineCausalResidualConv(nn.Module):
    """Lightweight causal local Conv1d for full-P resolution."""

    def __init__(self, d_model: int = 96, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.pad_left = kernel_size - 1
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, p, d = x.shape
        xt = F.pad(x.reshape(b * n, p, d).transpose(1, 2), (self.pad_left, 0))
        y = F.silu(self.dw(xt)).transpose(1, 2).reshape(b, n, p, d)
        return self.norm(x + self.drop(self.pw(y)))


class ExactCausalPeriodicTapGate(nn.Module):
    """Fast fused strictly causal periodic tap gate with anomaly awareness."""

    def __init__(
        self,
        d_model: int = 96,
        target_lags: Tuple[int, ...] = (23, 47, 71, 167),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_lags = target_lags
        self.num_slots = 1 + len(target_lags)
        self.max_lag = max(target_lags) if target_lags else 0
        self.v_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, self.num_slots)
        self.anom_proj = nn.Linear(1, self.num_slots)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.record_diagnostics = False
        self.last_mean_gates: Optional[List[float]] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, p, d = x.shape
        x_lag24 = F.pad(x[:, :, :-24, :], (0, 0, 24, 0)) if p > 24 else torch.zeros_like(x)
        anom = (x - x_lag24).abs().mean(dim=-1, keepdim=True)
        logits = self.gate_proj(x) + self.anom_proj(anom)

        p_idx = torch.arange(p, device=x.device).unsqueeze(1)
        lags_t = torch.tensor((0,) + self.target_lags, device=x.device).unsqueeze(0)
        valid = (p_idx >= lags_t).view(1, 1, p, self.num_slots)
        logits = logits.masked_fill(~valid, -1e4)
        weights = F.softmax(logits.float(), dim=-1).to(dtype=x.dtype)

        if self.record_diagnostics and not self.training:
            with torch.no_grad():
                self.last_mean_gates = [
                    round(float(weights[:, :, -1, s].mean().item()), 4) for s in range(self.num_slots)
                ]

        v = self.v_proj(x)
        v_pad = F.pad(v, (0, 0, self.max_lag, 0))
        acc = weights[..., 0:1] * x
        for idx, lag in enumerate(self.target_lags):
            if lag < p:
                v_sl = v_pad[:, :, self.max_lag - lag : self.max_lag - lag + p, :]
                acc = acc + weights[..., idx + 1 : idx + 2] * v_sl
        return self.norm(x + self.drop(acc))


class CausalHaarDownsample(nn.Module):
    """Downsample P -> P/2 strictly within non-overlapping pairs [2k, 2k+1]."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        even = x[:, :, 0::2, :]
        odd = x[:, :, 1::2, :]
        low = (even + odd) * inv_sqrt2
        high = (odd - even) * inv_sqrt2
        return self.proj(torch.cat([low, high], dim=-1))


def causal_right_shift_upsample(coarse: torch.Tensor, stride: int, target_p: int) -> torch.Tensor:
    """Strictly causal upsample: repeat stride times, then right-shift by (stride - 1)."""
    up = coarse.repeat_interleave(stride, dim=2)
    shift = stride - 1
    if shift > 0:
        up = F.pad(up[:, :, :-shift, :], (0, 0, shift, 0))
    return up[:, :, :target_p, :]


class SpectralTimeNextPatchHead(nn.Module):
    """Dual-domain (FP32 irFFT + time linear) Next-Patch Prediction head."""

    def __init__(self, out_dim: int = 96, patch_size: int = 12):
        super().__init__()
        self.patch_size = patch_size
        self.num_freqs = patch_size // 2 + 1
        self.spec_head = nn.Linear(out_dim, self.num_freqs * 2)
        self.time_head = nn.Linear(out_dim, patch_size)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y_time = self.time_head(h).float()
        raw_spec = self.spec_head(h).float()
        sr, si = raw_spec.chunk(2, dim=-1)
        y_spec = torch.fft.irfft(torch.complex(sr, si), n=self.patch_size, dim=-1, norm="ortho")
        return y_spec + y_time


class CausalSparsePeriodicAttentionLayer(nn.Module):
    """Strictly causal sparse periodic attention with bias-free Cosine QK-Norm and Pre-LN."""

    def __init__(
        self,
        d_model: int = 96,
        nhead: int = 4,
        anchors: Tuple[int, ...] = (0, 1, 2, 3, 4, 23, 24, 47, 48, 71, 143, 167),
        ffn_mult: int = 2,
        dropout: float = 0.1,
        max_logit_scale: float = 20.0,
        max_rel_bias: float = 15.0,
        use_regime_gate: bool = False,
        mask_unsupervised_last_anchor: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.anchors = anchors
        self.num_anchors = len(anchors)
        self.max_lag = max(anchors)
        self.max_logit_scale = float(max_logit_scale)
        self.max_rel_bias = float(max_rel_bias)
        self.use_regime_gate = bool(use_regime_gate)
        self.mask_unsupervised_last_anchor = bool(mask_unsupervised_last_anchor)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.logit_scale = nn.Parameter(torch.full((1, nhead, 1, 1), math.log(10.0)))
        self.rel_bias = nn.Parameter(torch.zeros(1, nhead, 1, self.num_anchors))
        self.out_proj = nn.Linear(d_model, d_model)
        if self.use_regime_gate:
            # Strictly causal regime-shift gate from [|x_p - x_{p-24}|, |x_p - x_{p-168}|]
            # Initialized near gate ~0.88 (bias=2.0, weight=0.0) so normal days flow freely
            # while abrupt regime shifts can attenuate stale periodic attention context.
            self.regime_gate = nn.Linear(2, d_model)
            nn.init.zeros_(self.regime_gate.weight)
            nn.init.constant_(self.regime_gate.bias, 2.0)
        else:
            self.regime_gate = None
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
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

        # Fix PIT-D11: when mask_unsupervised_last_anchor=True, disallow lag == p - 1 (which fires only at
        # unsupervised NPP tail patch p-1) without changing rel_bias shape so checkpoints stay strict=True compatible.
        eff_lag_limit = max(1, p - 1) if self.mask_unsupervised_last_anchor else p

        if p <= 256:
            attn_bias = torch.full((1, self.nhead, p, p), float("-inf"), device=x.device, dtype=q.dtype)
            for m_idx, lag in enumerate(self.anchors):
                if lag < eff_lag_limit:
                    rows = torch.arange(lag, p, device=x.device)
                    cols = rows - lag
                    attn_bias[:, :, rows, cols] = rel_bias[:, :, 0, m_idx : m_idx + 1].to(dtype=q.dtype)
            ctx = F.scaled_dot_product_attention(
                q, k, v,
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
        if self.regime_gate is not None:
            if p > 24:
                diff_24 = (x_norm[:, :, 24:, :] - x_norm[:, :, :-24, :]).abs().mean(dim=-1, keepdim=True)
                d24 = F.pad(diff_24, (0, 0, 24, 0))
            else:
                d24 = x_norm.new_zeros((b, n, p, 1))
            if p > 168:
                diff_long = (x_norm[:, :, 168:, :] - x_norm[:, :, :-168, :]).abs().mean(dim=-1, keepdim=True)
                d_long = F.pad(diff_long, (0, 0, 168, 0))
            elif p > 48:
                diff_long = (x_norm[:, :, 48:, :] - x_norm[:, :, :-48, :]).abs().mean(dim=-1, keepdim=True)
                d_long = F.pad(diff_long, (0, 0, 48, 0))
            else:
                d_long = x_norm.new_zeros((b, n, p, 1))
            g_reg = torch.sigmoid(self.regime_gate(torch.cat([d24, d_long], dim=-1)))
            attn_out = attn_out * g_reg
        h = x + self.drop(attn_out)
        return h + self.drop(self.ffn(self.norm2(h)))


# =============================================================================
# 4. Route-07 Stage-1 Architectures (R7C, R7E, R7A) & Cached GWNet
# =============================================================================

class R7CSPAFrameletCore(_BaseR07Stage1Core):
    """Phase-Shift Framelet + O(N*P*M) Sparse Periodic Attention core (adaptive anchors)."""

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
        mask_unsupervised_last_anchor: bool = False,
        mode: str = "pre-train",
        **_unused,
    ):
        super().__init__(patch_size=patch_size, used_length=used_length, mode=mode)
        num_patches = max(1, used_length // patch_size)
        self.anchors = resolve_adaptive_anchors(num_patches, anchors)
        self.mask_unsupervised_last_anchor = bool(mask_unsupervised_last_anchor)
        self.stem = FastPatchSpectralFrameletStem(
            adj_mx=adj_mx,
            patch_size=patch_size,
            d_model=d_model,
            lev=lev,
            steps_per_day=steps_per_day,
            use_phase_shift=True,
        )
        self.attn1 = CausalSparsePeriodicAttentionLayer(
            d_model,
            nhead=4,
            anchors=self.anchors,
            dropout=dropout,
            mask_unsupervised_last_anchor=self.mask_unsupervised_last_anchor,
        )
        self.s_mid = FastSpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
        self.attn2 = CausalSparsePeriodicAttentionLayer(
            d_model,
            nhead=4,
            anchors=self.anchors,
            dropout=dropout,
            mask_unsupervised_last_anchor=self.mask_unsupervised_last_anchor,
        )
        self.out_proj = nn.Sequential(nn.Linear(d_model, out_dim), nn.LayerNorm(out_dim))
        self.predictor = SpectralTimeNextPatchHead(out_dim, patch_size)

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        h = self.stem(history_data)
        h = self.attn1(h)
        h = self.s_mid(h)
        h = self.attn2(h)
        return self.out_proj(h)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "model": "R7C_SPAFramelet",
            "anchors": list(self.anchors),
            "attn1_final_weights": self.attn1.last_final_attn,
            "attn2_final_weights": self.attn2.last_final_attn,
            "attn1_logit_scale": [
                round(float(x), 4)
                for x in self.attn1.get_clamped_logit_scale().detach().view(-1).cpu().tolist()
            ],
            "attn2_logit_scale": [
                round(float(x), 4)
                for x in self.attn2.get_clamped_logit_scale().detach().view(-1).cpu().tolist()
            ],
            "band_theta_rad": self.stem.band_theta.detach().float().squeeze(-1).cpu().tolist(),
        }


class R7EHybridPyramidSPACore(_BaseR07Stage1Core):
    """Hybrid Dual-View Framelet + 2-Level Causal Pyramid + Sparse Periodic Attention core."""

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
        mode: str = "pre-train",
        **_unused,
    ):
        super().__init__(patch_size=patch_size, used_length=used_length, mode=mode)
        num_patches = max(1, used_length // patch_size)
        self.anchors = resolve_adaptive_anchors(num_patches, anchors)
        self.stem = FastPatchSpectralFrameletStem(
            adj_mx=adj_mx,
            patch_size=patch_size,
            d_model=d_model,
            lev=lev,
            steps_per_day=steps_per_day,
            dual_view_rank=8,
        )
        self.fine_blk = FineCausalResidualConv(d_model, kernel_size=3, dropout=dropout)
        self.down2 = CausalHaarDownsample(d_model)
        self.mid_t1 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=1, ffn_mult=2, dropout=dropout)
        self.mid_s = FastSpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
        self.mid_t2 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=4, ffn_mult=2, dropout=dropout)
        self.pyr_gate = nn.Linear(d_model, 2)
        self.pyr_norm = nn.LayerNorm(d_model)
        self.spa = CausalSparsePeriodicAttentionLayer(d_model, nhead=4, anchors=self.anchors, dropout=dropout)
        self.out_proj = nn.Sequential(nn.Linear(d_model, out_dim), nn.LayerNorm(out_dim))
        self.predictor = SpectralTimeNextPatchHead(out_dim, patch_size)

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        h = self.stem(history_data)
        p = h.shape[2]
        h_f = self.fine_blk(h)
        c2 = self.mid_t2(self.mid_s(self.mid_t1(self.down2(h_f))))
        u2 = causal_right_shift_upsample(c2, stride=2, target_p=p)
        w = F.softmax(self.pyr_gate(h_f).float(), dim=-1).to(dtype=h.dtype)
        h = self.pyr_norm(h_f + w[..., 0:1] * h_f + w[..., 1:2] * u2)
        h = self.spa(h)
        return self.out_proj(h)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "model": "R7E_HybridPyramidSPA",
            "anchors": list(self.anchors),
            "spa_final_weights": self.spa.last_final_attn,
            "spa_logit_scale": [
                round(float(x), 4)
                for x in self.spa.get_clamped_logit_scale().detach().view(-1).cpu().tolist()
            ],
        }


class R7ACausalSpectralPyramidCore(_BaseR07Stage1Core):
    """Attention-free 3-level Causal Spectral-Framelet Pyramid + Adaptive Periodic Tap core."""

    def __init__(
        self,
        adj_mx: np.ndarray,
        patch_size: int = 12,
        d_model: int = 96,
        out_dim: int = 96,
        lev: int = 1,
        dropout: float = 0.1,
        used_length: int = 2016,
        target_lags: Optional[Tuple[int, ...]] = None,
        steps_per_day: int = 288,
        mode: str = "pre-train",
        **_unused,
    ):
        super().__init__(patch_size=patch_size, used_length=used_length, mode=mode)
        num_patches = max(1, used_length // patch_size)
        self.target_lags = resolve_adaptive_target_lags(num_patches, target_lags)
        self.stem = FastPatchSpectralFrameletStem(
            adj_mx=adj_mx,
            patch_size=patch_size,
            d_model=d_model,
            lev=lev,
            steps_per_day=steps_per_day,
        )
        self.fine_blk = FineCausalResidualConv(d_model, kernel_size=3, dropout=dropout)

        self.down2 = CausalHaarDownsample(d_model)
        self.mid_t1 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=1, ffn_mult=2, dropout=dropout)
        self.mid_s = FastSpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
        self.mid_t2 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=4, ffn_mult=2, dropout=dropout)

        self.down4 = CausalHaarDownsample(d_model)
        self.coarse_t1 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=1, ffn_mult=2, dropout=dropout)
        self.coarse_s = FastSpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
        self.coarse_t2 = FusedCausalGatedConvBlock(d_model, kernel_size=5, dilation=6, ffn_mult=2, dropout=dropout)

        self.scale_gate = nn.Linear(d_model, 3)
        self.fuse_norm = nn.LayerNorm(d_model)
        self.periodic_tap = ExactCausalPeriodicTapGate(d_model, target_lags=self.target_lags, dropout=dropout)
        self.out_proj = nn.Sequential(nn.Linear(d_model, out_dim), nn.LayerNorm(out_dim))
        self.predictor = SpectralTimeNextPatchHead(out_dim, patch_size)

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        h = self.stem(history_data)
        p = h.shape[2]
        h_fine = self.fine_blk(h)

        c2 = self.mid_t2(self.mid_s(self.mid_t1(self.down2(h_fine))))
        c4 = self.coarse_t2(self.coarse_s(self.coarse_t1(self.down4(c2))))

        u2 = causal_right_shift_upsample(c2, stride=2, target_p=p)
        u4 = causal_right_shift_upsample(c4, stride=4, target_p=p)

        w = F.softmax(self.scale_gate(h_fine).float(), dim=-1).to(dtype=h.dtype)
        fused = w[..., 0:1] * h_fine + w[..., 1:2] * u2 + w[..., 2:3] * u4
        h_out = self.fuse_norm(h_fine + fused)
        h_out = self.periodic_tap(h_out)
        return self.out_proj(h_out)

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "model": "R7A_CSFPyramid",
            "target_lags": list(self.target_lags),
            "periodic_gates": self.periodic_tap.last_mean_gates,
        }


class R7CV3SPAFrameletCore(_BaseR07Stage1Core):
    """Gen-3 surgical upgrade of R7C addressing ISSUE-02/03/05/08 + causal regime gate.

    Fixes:
    - ISSUE-02: small-scale tod/dow PE (std=0.02) + Post-Add LayerNorm (preserves real-time flow).
    - ISSUE-03: node-shared band_gain [num_bands, num_freqs, 1] (zero node-indexed params -> N-agnostic).
    - ISSUE-08: affine-free output LayerNorm + head dropout + VICReg-style rep_reg_loss to cure rank collapse.
    - Regime Gate: optional strictly causal daily/multi-day deviation residual gate in SPA.
    """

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
        num_spa_layers: int = 2,
        use_regime_gate: bool = True,
        head_dropout: float = 0.1,
        mask_unsupervised_last_anchor: bool = False,
        mode: str = "pre-train",
        **_unused,
    ):
        super().__init__(patch_size=patch_size, used_length=used_length, mode=mode)
        num_patches = max(1, used_length // patch_size)
        self.anchors = resolve_adaptive_anchors(num_patches, anchors)
        self.num_spa_layers = max(1, int(num_spa_layers))
        self.use_regime_gate = bool(use_regime_gate)
        self.mask_unsupervised_last_anchor = bool(mask_unsupervised_last_anchor)
        self.stem = FastPatchSpectralFrameletStem(
            adj_mx=adj_mx,
            patch_size=patch_size,
            d_model=d_model,
            lev=lev,
            steps_per_day=steps_per_day,
            use_phase_shift=True,
            v3_norm=True,
            node_shared_gain=True,
        )
        self.spa_layers = nn.ModuleList(
            [
                CausalSparsePeriodicAttentionLayer(
                    d_model,
                    nhead=4,
                    anchors=self.anchors,
                    dropout=dropout,
                    use_regime_gate=self.use_regime_gate,
                    mask_unsupervised_last_anchor=self.mask_unsupervised_last_anchor,
                )
                for _ in range(self.num_spa_layers)
            ]
        )
        self.spatial_layers = nn.ModuleList(
            [
                FastSpatialFrameletMix(adj_mx, d_model, lev=lev, dropout=dropout)
                for _ in range(max(1, self.num_spa_layers - 1))
            ]
        )
        # Fix ISSUE-08: elementwise_affine=False prevents AdamW from shrinking channel gammas to 0
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, out_dim),
            nn.LayerNorm(out_dim, elementwise_affine=False),
        )
        self.head_drop = nn.Dropout(float(head_dropout))
        self.predictor = SpectralTimeNextPatchHead(out_dim, patch_size)

    def _encode_impl(self, history_data: torch.Tensor) -> torch.Tensor:
        h = self.stem(history_data)
        for idx, spa in enumerate(self.spa_layers):
            h = spa(h)
            if idx < len(self.spatial_layers):
                h = self.spatial_layers[idx](h)
        return self.out_proj(h)

    def predict_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.head_drop(h))

    def get_diagnostics(self) -> Dict[str, Any]:
        diag: Dict[str, Any] = {
            "model": "R7C_v3_SPAFramelet",
            "anchors": list(self.anchors),
            "num_spa_layers": self.num_spa_layers,
            "use_regime_gate": self.use_regime_gate,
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


R7A_CSF_PYRAMID_CORE = R7ACausalSpectralPyramidCore

STAGE1_CORE_REGISTRY = {
    "r7c_spa_framelet": R7CSPAFrameletCore,
    "r7c_v3_spa_framelet": R7CV3SPAFrameletCore,
    "r7e_hybrid_pyramid_spa": R7EHybridPyramidSPACore,
    "r7a_csf_pyramid": R7ACausalSpectralPyramidCore,
    "dop_opt": DoPOptPretrainCore,
}


def build_r07_stage1_core(
    arch_name: str,
    adj_mx: np.ndarray,
    *,
    patch_size: int = 12,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    dropout: float = 0.1,
    used_length: int = 2016,
    anchors: Optional[Tuple[int, ...]] = None,
    target_lags: Optional[Tuple[int, ...]] = None,
    steps_per_day: int = 288,
    num_spa_layers: int = 2,
    use_regime_gate: bool = False,
    head_dropout: float = 0.0,
    mask_unsupervised_last_anchor: bool = False,
    mode: str = "pre-train",
) -> _BaseR07Stage1Core:
    """Instantiate one of the Route-07 Stage-1 architectures or DoP_Opt."""
    key = str(arch_name).lower()
    if key not in STAGE1_CORE_REGISTRY:
        raise ValueError(f"Unknown R07 arch_name {arch_name!r}; expected one of {sorted(STAGE1_CORE_REGISTRY)}")
    cls = STAGE1_CORE_REGISTRY[key]
    return cls(
        adj_mx=adj_mx,
        patch_size=patch_size,
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        dropout=dropout,
        used_length=used_length,
        anchors=anchors,
        target_lags=target_lags,
        steps_per_day=steps_per_day,
        num_spa_layers=num_spa_layers,
        use_regime_gate=use_regime_gate,
        head_dropout=head_dropout,
        mask_unsupervised_last_anchor=mask_unsupervised_last_anchor,
        mode=mode,
    )


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-4)))


class ConflictAwareFusionGate(nn.Module):
    """Layer-2 node-agnostic monotonic conflict gate for DoP Stage-2 fusion (S2+S3).

    Measures strictly causal boundary/window continuity between real-time short flow
    (t-L..t-1) and each long-range prior (step t..t+P-1 of awakened Stage-1 predictor(H_P'')
    and 7-day periodic_flow) at both node-level (local drift/incident) and city-level
    (macro holiday/regime shift). Uses a positive-slope deadzone exponential decay so:
    - Normal regimes (d <= tau): gate == 1.0 (exact identity with verbatim DoP fusion).
    - Extreme regime shifts (d >> tau): gate smoothly decays in (0, 1] without any >1.0
      inverted rescaling (immune to PIT-D7 ReLU deadzone collapse).

    Modes:
    - "legacy": 256-channel direct raw params + 5-10min boundary discrepancy (Exp 025 exact).
    - "shared_v2": 1-channel shared physical scalar gate (8 params) + zero-origin delta
      reparameterization (immune to coupled Adam weight_decay collapse toward tau=0.743, PIT-D13)
      + multi-scale 5/10/20min boundary-window discrepancy.
    - "channel_v2": 256-channel + zero-origin delta reparameterization + multi-scale discrepancy.
    """

    VALID_MODES = ("legacy", "shared_v2", "channel_v2")

    def __init__(
        self,
        channels: int = 256,
        init_tau_node: float = 0.35,
        init_tau_city: float = 0.25,
        init_alpha_node: float = 1.0,
        init_alpha_city: float = 1.5,
        min_tau: float = 0.05,
        mode: str = "legacy",
    ):
        super().__init__()
        mode_l = str(mode or "legacy").lower()
        if mode_l not in self.VALID_MODES:
            raise ValueError(f"Unknown ConflictAwareFusionGate mode {mode!r}; expected {self.VALID_MODES}")
        self.mode = mode_l
        self.channels = int(channels)
        self.param_channels = 1 if mode_l == "shared_v2" else int(channels)
        self.zero_origin = mode_l != "legacy"
        self.multiscale = mode_l != "legacy"
        self.min_tau = float(min_tau)

        tau_n_raw = _inv_softplus(max(init_tau_node - self.min_tau, 1e-3))
        tau_c_raw = _inv_softplus(max(init_tau_city - self.min_tau, 1e-3))
        alp_n_raw = _inv_softplus(init_alpha_node)
        alp_c_raw = _inv_softplus(init_alpha_city)

        self._base_tau_node = tau_n_raw if self.zero_origin else 0.0
        self._base_tau_city = tau_c_raw if self.zero_origin else 0.0
        self._base_alpha_node = alp_n_raw if self.zero_origin else 0.0
        self._base_alpha_city = alp_c_raw if self.zero_origin else 0.0

        init_tn = 0.0 if self.zero_origin else tau_n_raw
        init_tc = 0.0 if self.zero_origin else tau_c_raw
        init_an = 0.0 if self.zero_origin else alp_n_raw
        init_ac = 0.0 if self.zero_origin else alp_c_raw
        shape = (1, self.param_channels, 1, 1)

        self.his_tau_node = nn.Parameter(torch.full(shape, init_tn))
        self.his_tau_city = nn.Parameter(torch.full(shape, init_tc))
        self.his_alpha_node = nn.Parameter(torch.full(shape, init_an))
        self.his_alpha_city = nn.Parameter(torch.full(shape, init_ac))

        self.per_tau_node = nn.Parameter(torch.full(shape, init_tn))
        self.per_tau_city = nn.Parameter(torch.full(shape, init_tc))
        self.per_alpha_node = nn.Parameter(torch.full(shape, init_an))
        self.per_alpha_city = nn.Parameter(torch.full(shape, init_ac))

    def _boundary_discrepancy(
        self,
        short_flow: torch.Tensor,
        prior_flow: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute node-level and city-mean causal boundary conflict [B, 1, N, 1] in z-score units."""
        # short_flow: [B, L, N] (ends at t-1); prior_flow: [B, P, N] (starts at t)
        x_last = short_flow[:, -1, :]
        p_first = prior_flow[:, 0, :]
        d1 = (x_last - p_first).abs()
        if short_flow.shape[1] >= 2 and prior_flow.shape[1] >= 2:
            x_end2 = short_flow[:, -2:, :].mean(dim=1)
            p_beg2 = prior_flow[:, :2, :].mean(dim=1)
            d2 = (x_end2 - p_beg2).abs()
            if self.multiscale and short_flow.shape[1] >= 4 and prior_flow.shape[1] >= 4:
                x_end4 = short_flow[:, -4:, :].mean(dim=1)
                p_beg4 = prior_flow[:, :4, :].mean(dim=1)
                d4 = (x_end4 - p_beg4).abs()
                d_node = 0.4 * d1 + 0.3 * d2 + 0.3 * d4
            else:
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
        tau_n = self.min_tau + F.softplus(tau_node_raw + self._base_tau_node)
        tau_c = self.min_tau + F.softplus(tau_city_raw + self._base_tau_city)
        alp_n = F.softplus(alpha_node_raw + self._base_alpha_node)
        alp_c = F.softplus(alpha_city_raw + self._base_alpha_city)
        excess = alp_n * F.relu(d_node - tau_n) + alp_c * F.relu(d_city - tau_c)
        return torch.exp(-excess.clamp(max=20.0))

    def get_effective_params(self) -> Dict[str, float]:
        """Return summary of effective positive (tau, alpha) gate thresholds/slopes."""
        with torch.no_grad():
            items = {
                "his_tau_node": self.min_tau + F.softplus(self.his_tau_node.float() + self._base_tau_node),
                "his_tau_city": self.min_tau + F.softplus(self.his_tau_city.float() + self._base_tau_city),
                "his_alpha_node": F.softplus(self.his_alpha_node.float() + self._base_alpha_node),
                "his_alpha_city": F.softplus(self.his_alpha_city.float() + self._base_alpha_city),
                "per_tau_node": self.min_tau + F.softplus(self.per_tau_node.float() + self._base_tau_node),
                "per_tau_city": self.min_tau + F.softplus(self.per_tau_city.float() + self._base_tau_city),
                "per_alpha_node": F.softplus(self.per_alpha_node.float() + self._base_alpha_node),
                "per_alpha_city": F.softplus(self.per_alpha_city.float() + self._base_alpha_city),
            }
            return {k: round(float(v.mean().item()), 4) for k, v in items.items()}

    def compute_gates(
        self,
        short_flow: torch.Tensor,
        periodic_flow: torch.Tensor,
        his_prior: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (his_gate, per_gate) each of shape [B, C_param, N, 1] in (0, 1]."""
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


class R07CachedGraphWaveNetCore(nn.Module):
    """Verbatim DoP GraphWaveNet backend consuming frozen H_P'' with optional anti-shortcut & Layer-2 conflict gate."""

    def __init__(
        self,
        backend_args: Dict[str, Any],
        hidden_feature_dropout: float = 0.0,
        hidden_modality_dropout: float = 0.0,
        hidden_noise_std: float = 0.0,
        hidden_mult_noise_std: float = 0.0,
        use_conflict_gate: bool = False,
        conflict_aug_prob: float = 0.0,
        conflict_gate_mode: str = "legacy",
    ):
        super().__init__()
        self.hidden_feature_dropout = float(hidden_feature_dropout)
        self.hidden_modality_dropout = float(hidden_modality_dropout)
        self.hidden_noise_std = float(hidden_noise_std)
        self.hidden_mult_noise_std = float(hidden_mult_noise_std)
        self.use_conflict_gate = bool(use_conflict_gate)
        self.conflict_aug_prob = float(conflict_aug_prob)
        self.conflict_gate_mode = str(conflict_gate_mode or "legacy").lower()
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
            self.conflict_gate = ConflictAwareFusionGate(channels=skip_ch, mode=self.conflict_gate_mode)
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
        """Synthetic in-batch regime-mismatch augmentation during training only.

        Simulates:
        - Joint mismatch (40% of augmented samples): holiday crash where both priors are stale.
        - Periodic-only mismatch (30%): post-holiday where periodic is poisoned but H_P'' is valid.
        - History-only mismatch (30%): independent Stage-1 prior drift.
        In v2 modes, mixes full swap (50%) and partial convex blend lam~U[0.45, 0.95] (50%)
        so the gate also trains across medium-amplitude conflict transitions (e.g. Day 8 & early ramps).
        """
        if not self.training or self.conflict_aug_prob <= 0.0 or cached_hidden.shape[0] < 2:
            return cached_hidden, periodic_flow, his_prior
        b = cached_hidden.shape[0]
        dev = cached_hidden.device
        shift = int(torch.randint(1, b, (1,), device=dev).item())
        u = torch.rand((b,), device=dev)
        p_tot = self.conflict_aug_prob
        p_joint = p_tot * 0.4
        p_per = p_tot * 0.3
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
        if self.conflict_gate_mode == "legacy":
            if swap_his.any():
                m_h = swap_his.view(b, 1, 1)
                h_out = torch.where(m_h, torch.roll(cached_hidden, shifts=shift, dims=0), cached_hidden)
                if his_prior is not None:
                    hp_out = torch.where(m_h, torch.roll(his_prior, shifts=shift, dims=0), his_prior)
            if swap_per.any():
                m_p = swap_per.view(b, 1, 1)
                pf_out = torch.where(m_p, torch.roll(periodic_flow, shifts=shift, dims=0), periodic_flow)
        else:
            # v2: half full swap (lam=1.0) + half convex blend (lam in [0.45, 0.95])
            lam_base = torch.where(
                torch.rand((b,), device=dev) < 0.5,
                torch.ones((b,), device=dev, dtype=cached_hidden.dtype),
                (0.45 + 0.50 * torch.rand((b,), device=dev)).to(dtype=cached_hidden.dtype),
            ).view(b, 1, 1)
            if swap_his.any():
                w_h = torch.where(swap_his.view(b, 1, 1), lam_base, torch.zeros_like(lam_base))
                h_out = (1.0 - w_h) * cached_hidden + w_h * torch.roll(cached_hidden, shifts=shift, dims=0)
                if his_prior is not None:
                    w_hp = w_h.to(dtype=his_prior.dtype)
                    hp_out = (1.0 - w_hp) * his_prior + w_hp * torch.roll(his_prior, shifts=shift, dims=0)
            if swap_per.any():
                w_p = torch.where(swap_per.view(b, 1, 1), lam_base, torch.zeros_like(lam_base)).to(
                    dtype=periodic_flow.dtype
                )
                pf_out = (1.0 - w_p) * periodic_flow + w_p * torch.roll(periodic_flow, shifts=shift, dims=0)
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
