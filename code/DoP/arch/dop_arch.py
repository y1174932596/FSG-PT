"""BasicTS v1 model wrappers around DoPPretrainCore and DoPForecastCore."""

from typing import Dict, Optional

import torch
from torch import nn

from ..config.dop_config import DoPForecastConfig, DoPPretrainConfig
from ..data import load_dop_adj
from .core import DoPForecastCore, DoPPretrainCore


def _assemble_3ch(values: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
    """Combine normalized flow [B, L, N] and timestamps [B, L, 2] into [B, L, N, 3]."""
    num_nodes = values.shape[-1]
    ts_expanded = timestamps.unsqueeze(2).expand(-1, -1, num_nodes, -1)
    return torch.cat([values.unsqueeze(-1), ts_expanded], dim=-1)


class DoPPretrainForForecasting(nn.Module):
    """BasicTS v1 wrapper for DoP Stage-1 decoder-only Next Patch Prediction pretraining.

    forward receives:
        inputs: [samples, seq_len, num_nodes] (Z-score normalized flow)
        inputs_timestamps: [samples, seq_len, 2] ([tod in [0,1), dow in {0..6}])
    returns dict:
        prediction: [samples, (P-1)*patch_size, num_nodes]
        targets:    [samples, (P-1)*patch_size, num_nodes]
    """

    def __init__(self, config: DoPPretrainConfig):
        super().__init__()
        self.config = config
        adj_mx = config.adj_mx
        if adj_mx is None:
            adj_mx, _ = load_dop_adj(
                config.dataset_name,
                adj_type="original",
                dataset_dir=config.dataset_dir,
            )
        self.core = DoPPretrainCore(
            patch_size=config.patch_size,
            in_channel=config.in_channel,
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            dropout=config.dropout,
            temporal_decoder_1_depth=config.temporal_decoder_1_depth,
            temporal_decoder_2_depth=config.temporal_decoder_2_depth,
            adj_mx=adj_mx,
            used_length=config.used_length,
            mode="pre-train",
        )

    def forward(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        history_3ch = _assemble_3ch(inputs, inputs_timestamps)
        prediction, label_full = self.core(history_data=history_3ch)
        return {"prediction": prediction, "targets": label_full}


class DoPForecastForForecasting(nn.Module):
    """BasicTS v1 wrapper for DoP Stage-2 frozen-pretrain enhanced forecasting.

    forward receives:
        inputs:                 [samples, short_len, num_nodes] (normalized flow)
        inputs_timestamps:      [samples, short_len, 2]
        long_inputs:            [samples, long_len, num_nodes] (normalized or zero-masked)
        long_inputs_timestamps: [samples, long_len, 2] (or zero-masked)
    returns:
        prediction: [samples, output_len, num_nodes]
    """

    def __init__(self, config: DoPForecastConfig):
        super().__init__()
        self.config = config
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

        pretrain_args = {
            "patch_size": config.patch_size,
            "in_channel": config.in_channel,
            "embed_dim": config.embed_dim,
            "num_heads": config.num_heads,
            "mlp_ratio": config.mlp_ratio,
            "dropout": config.pretrain_dropout,
            "temporal_decoder_1_depth": config.temporal_decoder_1_depth,
            "temporal_decoder_2_depth": config.temporal_decoder_2_depth,
            "adj_mx": adj_ori,
            "used_length": config.used_length,
            "mode": "forecasting",
        }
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
        self.core = DoPForecastCore(
            dataset_name=config.dataset_name,
            pre_trained_path=config.pre_trained_path,
            pretrain_args=pretrain_args,
            backend_args=backend_args,
            freeze_pretrain_eval=config.freeze_pretrain_eval,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        inputs_timestamps: torch.Tensor,
        long_inputs: torch.Tensor,
        long_inputs_timestamps: torch.Tensor,
        long_inputs_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        short_3ch = _assemble_3ch(inputs, inputs_timestamps)
        long_3ch = _assemble_3ch(long_inputs, long_inputs_timestamps)
        y_hat = self.core(history_data=short_3ch, long_history_data=long_3ch)
        return y_hat.squeeze(-1)
