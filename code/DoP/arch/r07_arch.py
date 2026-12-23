"""BasicTS v1 model wrappers for Route-07 Stage-1 pretraining and cached Stage-2 forecasting."""

from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch
from torch import nn

from ..config.r07_config import (
    R07CachedForecastConfig,
    R07OnlineForecastConfig,
    R07PretrainConfig,
)
from ..data import load_dop_adj
from .core import _strip_pretrain_state_dict_prefixes
from .dop_arch import _assemble_3ch
from .r07_core import (
    R07CachedGraphWaveNetCore,
    build_r07_stage1_core,
    compute_rep_reg_loss,
)


class R07PretrainForForecasting(nn.Module):
    """BasicTS v1 Stage-1 wrapper for Route-07 Spectral-Framelet architectures & DoP_Opt.

    Keeps BasicTSRunner in FP32 so GradScaler is never active, and optionally applies
    CUDA BF16 autocast inside the Stage-1 core while casting outputs back to FP32.
    """

    def __init__(self, config: R07PretrainConfig):
        super().__init__()
        self.config = config
        adj_mx = config.adj_mx
        if adj_mx is None:
            adj_mx, _ = load_dop_adj(
                config.dataset_name,
                adj_type="original",
                dataset_dir=config.dataset_dir,
            )
        self.core = build_r07_stage1_core(
            arch_name=config.arch_name,
            adj_mx=adj_mx,
            patch_size=config.patch_size,
            d_model=config.d_model,
            out_dim=config.out_dim,
            lev=config.lev,
            dropout=config.dropout,
            used_length=config.used_length,
            anchors=tuple(config.anchors) if config.anchors is not None else None,
            target_lags=tuple(config.target_lags) if config.target_lags is not None else None,
            steps_per_day=config.steps_per_day,
            num_spa_layers=config.num_spa_layers,
            use_regime_gate=config.use_regime_gate,
            head_dropout=config.head_dropout,
            mask_unsupervised_last_anchor=bool(getattr(config, "mask_unsupervised_last_anchor", False)),
            mode="pre-train",
        )

    def _autocast_ctx(self, x: torch.Tensor):
        if bool(self.config.use_bf16 and x.is_cuda):
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def encode_last_patch(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
    ) -> torch.Tensor:
        """Encode [B, T, N] + [B, T, 2] -> frozen final patch representation [B, N, out_dim] (FP32)."""
        history_3ch = _assemble_3ch(inputs, inputs_timestamps)
        with self._autocast_ctx(inputs):
            h = self.core.encode(history_3ch)
        return h[:, :, -1, :].float()

    def encode_last_patch_with_prior(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
    ):
        """Encode [B, T, N] + [B, T, 2] -> (H_P'' [B, N, out_dim], predictor(H_P'') [B, 12, N]) in z-score space."""
        history_3ch = _assemble_3ch(inputs, inputs_timestamps)
        with self._autocast_ctx(inputs):
            h = self.core.encode(history_3ch)
            h_last = h[:, :, -1, :]
            y_prior = self.core.predictor(h_last)
        return h_last.float(), y_prior.transpose(1, 2).float()

    def forward(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        history_3ch = _assemble_3ch(inputs, inputs_timestamps)
        rep_w = float(getattr(self.config, "rep_reg_weight", 0.0))
        tail_w = float(getattr(self.config, "tail_loss_weight", 1.0))
        if self.training and (rep_w > 0.0 or tail_w > 1.0):
            with self._autocast_ctx(inputs):
                sliced = self.core._slice_history(history_3ch)
                h = self.core._encode_impl(sliced)
                pred = self.core.predict_from_hidden(h)[:, :, :-1, :]
                b, n, pm1, ps = pred.shape
                pred_flat = pred.reshape(b, n, pm1 * ps).transpose(1, 2)
                label_flat = sliced[:, self.core.patch_size :, :, 0]
            out: Dict[str, Any] = {
                "prediction": pred_flat.float(),
                "targets": label_flat.float(),
            }
            if rep_w > 0.0:
                # Fix PIT-D11: only regularize supervised patches 0..P-2, never unsupervised tail p=P-1.
                out["rep_reg_loss"] = compute_rep_reg_loss(h[:, :, :-1, :]) * rep_w
            if tail_w > 1.0:
                out["tail_loss_weight"] = tail_w
                out["tail_steps"] = int(getattr(self.config, "tail_steps", 288))
            return out
        with self._autocast_ctx(inputs):
            prediction, label_full = self.core(history_3ch)
        return {"prediction": prediction.float(), "targets": label_full.float()}


class R07CachedForecastForForecasting(nn.Module):
    """BasicTS v1 Stage-2 wrapper consuming offline-cached H_P'' + periodic flow + GraphWaveNet."""

    def __init__(self, config: R07CachedForecastConfig):
        super().__init__()
        self.config = config
        supports = config.supports
        if supports is None:
            adj_dt, _ = load_dop_adj(
                config.dataset_name,
                adj_type="doubletransition",
                dataset_dir=config.dataset_dir,
            )
            supports = [torch.tensor(mat) for mat in adj_dt]

        backend_args = {
            "num_nodes": config.num_nodes,
            "supports": supports,
            "dropout": config.backend_dropout,
            "gcn_bool": config.gcn_bool,
            "addaptadj": config.addaptadj,
            "aptinit": config.aptinit,
            "in_dim": config.backend_in_dim,
            "out_dim": config.output_len,
            "residual_channels": config.residual_channels,
            "dilation_channels": config.dilation_channels,
            "skip_channels": config.skip_channels,
            "end_channels": config.end_channels,
            "kernel_size": config.kernel_size,
            "blocks": config.blocks,
            "layers": config.layers,
        }
        self.core = R07CachedGraphWaveNetCore(
            backend_args,
            hidden_feature_dropout=config.hidden_feature_dropout,
            hidden_modality_dropout=config.hidden_modality_dropout,
            hidden_noise_std=config.hidden_noise_std,
            hidden_mult_noise_std=config.hidden_mult_noise_std,
            use_conflict_gate=bool(getattr(config, "use_conflict_gate", False)),
            conflict_aug_prob=float(getattr(config, "conflict_aug_prob", 0.0)),
            conflict_gate_mode=str(getattr(config, "conflict_gate_mode", "legacy")),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
        cached_hidden: torch.Tensor,
        periodic_flow: torch.Tensor,
        his_prior: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        short_3ch = _assemble_3ch(inputs, inputs_timestamps)
        return self.core(
            short_3ch=short_3ch,
            cached_hidden=cached_hidden.float(),
            periodic_flow=periodic_flow.float(),
            his_prior=his_prior.float() if his_prior is not None else None,
            long_inputs_valid=long_inputs_valid,
        )


class R07OnlineForecastForForecasting(nn.Module):
    """BasicTS v1 Stage-2 wrapper running a frozen Stage-1 R07 encoder online + verbatim GraphWaveNet.

    Matches upstream DoPForecastCore semantics: when freeze_pretrain_eval=False (default),
    the frozen Stage-1 backbone remains in .train() mode during Stage-2 training (injecting
    its native dropout stochasticity into H_P'') and automatically switches to .eval() in eval mode.
    """

    def __init__(self, config: R07OnlineForecastConfig):
        super().__init__()
        self.config = config
        self.freeze_pretrain_eval = bool(config.freeze_pretrain_eval)

        adj_ori = config.adj_mx_ori
        if adj_ori is None:
            adj_ori, _ = load_dop_adj(
                config.dataset_name,
                adj_type="original",
                dataset_dir=config.dataset_dir,
            )
        supports = config.supports
        if supports is None:
            adj_dt, _ = load_dop_adj(
                config.dataset_name,
                adj_type="doubletransition",
                dataset_dir=config.dataset_dir,
            )
            supports = [torch.tensor(mat) for mat in adj_dt]

        self.pre_trained_core = build_r07_stage1_core(
            arch_name=config.arch_name,
            adj_mx=adj_ori,
            patch_size=config.patch_size,
            d_model=config.d_model,
            out_dim=config.out_dim,
            lev=config.lev,
            dropout=config.pretrain_dropout,
            used_length=config.used_length,
            anchors=tuple(config.anchors) if config.anchors is not None else None,
            target_lags=tuple(config.target_lags) if config.target_lags is not None else None,
            steps_per_day=config.steps_per_day,
            num_spa_layers=config.num_spa_layers,
            use_regime_gate=config.use_regime_gate,
            head_dropout=config.head_dropout,
            mask_unsupervised_last_anchor=bool(getattr(config, "mask_unsupervised_last_anchor", False)),
            mode="forecasting",
        )
        if config.pre_trained_path:
            ckpt = torch.load(config.pre_trained_path, map_location="cpu")
            raw_sd = ckpt.get("model_state_dict", ckpt)
            cleaned_sd = _strip_pretrain_state_dict_prefixes(raw_sd)
            self.pre_trained_core.load_state_dict(cleaned_sd, strict=True)
        for param in self.pre_trained_core.parameters():
            param.requires_grad = False
        if self.freeze_pretrain_eval:
            self.pre_trained_core.eval()

        backend_args = {
            "num_nodes": config.num_nodes,
            "supports": supports,
            "dropout": config.backend_dropout,
            "gcn_bool": config.gcn_bool,
            "addaptadj": config.addaptadj,
            "aptinit": config.aptinit,
            "in_dim": config.backend_in_dim,
            "out_dim": config.output_len,
            "residual_channels": config.residual_channels,
            "dilation_channels": config.dilation_channels,
            "skip_channels": config.skip_channels,
            "end_channels": config.end_channels,
            "kernel_size": config.kernel_size,
            "blocks": config.blocks,
            "layers": config.layers,
        }
        self.core = R07CachedGraphWaveNetCore(
            backend_args,
            hidden_feature_dropout=config.hidden_feature_dropout,
            hidden_modality_dropout=config.hidden_modality_dropout,
            hidden_noise_std=config.hidden_noise_std,
            hidden_mult_noise_std=config.hidden_mult_noise_std,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_pretrain_eval:
            self.pre_trained_core.eval()
        return self

    def _autocast_ctx(self, x: torch.Tensor):
        if bool(self.config.use_bf16 and x.is_cuda):
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def forward(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
        long_inputs: Optional[torch.Tensor] = None,
        long_inputs_timestamps: Optional[torch.Tensor] = None,
        periodic_flow: Optional[torch.Tensor] = None,
        cached_hidden: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        short_3ch = _assemble_3ch(inputs, inputs_timestamps)
        if not self.training and cached_hidden is not None:
            h_last = cached_hidden.float()
        else:
            if long_inputs is None or long_inputs_timestamps is None:
                raise ValueError("long_inputs and long_inputs_timestamps are required for online Stage-1 encoding")
            used_len = int(self.config.used_length)
            long_tail = long_inputs[:, -used_len:, :] if long_inputs.shape[1] > used_len else long_inputs
            long_ts_tail = (
                long_inputs_timestamps[:, -used_len:, :]
                if long_inputs_timestamps.shape[1] > used_len
                else long_inputs_timestamps
            )
            long_3ch = _assemble_3ch(long_tail, long_ts_tail)
            with torch.no_grad():
                with self._autocast_ctx(long_tail):
                    h_seq = self.pre_trained_core.encode(long_3ch)
                h_last = h_seq[:, :, -1, :].float()
        if periodic_flow is None:
            if long_inputs is None:
                raise ValueError("periodic_flow or long_inputs must be provided")
            periodic_flow = long_inputs[:, : self.config.output_len, :]
        return self.core(
            short_3ch=short_3ch,
            cached_hidden=h_last,
            periodic_flow=periodic_flow.float(),
        )
