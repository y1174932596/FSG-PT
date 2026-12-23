"""BasicTS v1 model wrappers for FSG-PT v1.0.0 Stage-1 pretraining and Stage-2 forecasting."""

from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch
from torch import nn

from basicts.models.DoP.arch.dop_arch import _assemble_3ch
from basicts.models.DoP.data import load_dop_adj

from ..config.fsgpt_config import (
    FSGPTCachedForecastConfig,
    FSGPTOnlineForecastConfig,
    FSGPTPretrainConfig,
)
from .fsgpt_core import (
    MODEL_ID,
    MODEL_VERSION,
    FSGPTCachedGraphWaveNetCore,
    FSGPTPretrainCore,
    compute_rep_reg_loss,
    load_fsgpt_stage1_state_dict,
)


class FSGPTPretrainForForecasting(nn.Module):
    """BasicTS v1 Stage-1 wrapper for FSG-PT v1.0.0 Next-Patch Prediction."""

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __init__(self, config: FSGPTPretrainConfig):
        super().__init__()
        self.config = config
        adj_mx = config.adj_mx
        if adj_mx is None:
            adj_mx, _ = load_dop_adj(
                config.dataset_name,
                adj_type="original",
                dataset_dir=config.dataset_dir,
            )
        self.core = FSGPTPretrainCore(
            adj_mx=adj_mx,
            patch_size=config.patch_size,
            d_model=config.d_model,
            out_dim=config.out_dim,
            lev=config.lev,
            dropout=config.dropout,
            used_length=config.used_length,
            anchors=tuple(config.anchors) if config.anchors is not None else None,
            steps_per_day=config.steps_per_day,
            num_spa_layers=config.num_spa_layers,
            head_dropout=config.head_dropout,
            mask_unsupervised_last_anchor=bool(config.mask_unsupervised_last_anchor),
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
        """Encode [B, T, N] + [B, T, 2] -> (H_P'' [B, N, out_dim], predictor(H_P'') [B, 12, N])."""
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
        rep_w = float(self.config.rep_reg_weight)
        tail_w = float(self.config.tail_loss_weight)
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
                # PIT-D11 guard: regularize only supervised patches 0..P-2, never tail p=P-1.
                out["rep_reg_loss"] = compute_rep_reg_loss(h[:, :, :-1, :]) * rep_w
            if tail_w > 1.0:
                out["tail_loss_weight"] = tail_w
                out["tail_steps"] = int(self.config.tail_steps)
            return out
        with self._autocast_ctx(inputs):
            prediction, label_full = self.core(history_3ch)
        return {"prediction": prediction.float(), "targets": label_full.float()}


class FSGPTCachedForecastForForecasting(nn.Module):
    """BasicTS v1 Stage-2 wrapper consuming offline-cached H_P'' + y_prior + GraphWaveNet."""

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __init__(self, config: FSGPTCachedForecastConfig):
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
        self.core = FSGPTCachedGraphWaveNetCore(
            backend_args,
            hidden_feature_dropout=config.hidden_feature_dropout,
            hidden_modality_dropout=config.hidden_modality_dropout,
            hidden_noise_std=config.hidden_noise_std,
            hidden_mult_noise_std=config.hidden_mult_noise_std,
            use_conflict_gate=bool(config.use_conflict_gate),
            conflict_aug_prob=float(config.conflict_aug_prob),
            conflict_aug_mix=tuple(getattr(config, "conflict_aug_mix", (0.4, 0.3, 0.3))),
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


class FSGPTOnlineForecastForForecasting(nn.Module):
    """BasicTS v1 Stage-2 wrapper running a frozen Stage-1 FSG-PT encoder online + GraphWaveNet."""

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION

    def __init__(self, config: FSGPTOnlineForecastConfig):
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

        self.pre_trained_core = FSGPTPretrainCore(
            adj_mx=adj_ori,
            patch_size=config.patch_size,
            d_model=config.d_model,
            out_dim=config.out_dim,
            lev=config.lev,
            dropout=config.pretrain_dropout,
            used_length=config.used_length,
            anchors=tuple(config.anchors) if config.anchors is not None else None,
            steps_per_day=config.steps_per_day,
            num_spa_layers=config.num_spa_layers,
            head_dropout=config.head_dropout,
            mask_unsupervised_last_anchor=bool(config.mask_unsupervised_last_anchor),
            mode="forecasting",
        )
        if config.pre_trained_path:
            load_fsgpt_stage1_state_dict(
                self.pre_trained_core,
                config.pre_trained_path,
                allow_cross_city=bool(config.allow_cross_city_load),
            )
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
        self.core = FSGPTCachedGraphWaveNetCore(
            backend_args,
            hidden_feature_dropout=config.hidden_feature_dropout,
            hidden_modality_dropout=config.hidden_modality_dropout,
            hidden_noise_std=config.hidden_noise_std,
            hidden_mult_noise_std=config.hidden_mult_noise_std,
            use_conflict_gate=bool(config.use_conflict_gate),
            conflict_aug_prob=float(config.conflict_aug_prob),
            conflict_aug_mix=tuple(getattr(config, "conflict_aug_mix", (0.4, 0.3, 0.3))),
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
        his_prior: Optional[torch.Tensor] = None,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        short_3ch = _assemble_3ch(inputs, inputs_timestamps)
        if not self.training and cached_hidden is not None:
            h_last = cached_hidden.float()
            y_prior = his_prior.float() if his_prior is not None else None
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
                    h_last_raw = h_seq[:, :, -1, :]
                    y_prior_raw = (
                        self.pre_trained_core.predictor(h_last_raw).transpose(1, 2)
                        if self.core.use_conflict_gate
                        else None
                    )
                h_last = h_last_raw.float()
                y_prior = y_prior_raw.float() if y_prior_raw is not None else None
        if periodic_flow is None:
            if long_inputs is None:
                raise ValueError("periodic_flow or long_inputs must be provided")
            periodic_flow = long_inputs[:, : self.config.output_len, :]
        return self.core(
            short_3ch=short_3ch,
            cached_hidden=h_last,
            periodic_flow=periodic_flow.float(),
            his_prior=y_prior,
            long_inputs_valid=long_inputs_valid,
        )
