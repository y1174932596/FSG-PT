"""Configuration dataclasses and upstream dataset presets for DoP (CIKM 2025)."""

from dataclasses import dataclass
from typing import Any, Dict, Optional

from basicts.configs import BasicTSModelConfig


@dataclass
class DoPPretrainConfig(BasicTSModelConfig):
    """DoP Stage-1 Decoder-only Next Patch Prediction pretraining architecture config."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    patch_size: int = 12
    in_channel: int = 1
    embed_dim: int = 96
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.1
    temporal_decoder_1_depth: int = 2
    temporal_decoder_2_depth: int = 2
    used_length: int = 288 * 7
    adj_mx: Optional[Any] = None


@dataclass
class DoPForecastConfig(BasicTSModelConfig):
    """DoP Stage-2 frozen-pretrain enhanced GraphWaveNet forecasting architecture config."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    num_nodes: int = 170
    output_len: int = 12
    pre_trained_path: Optional[str] = ""
    # Pretrain backbone hyperparameters
    patch_size: int = 12
    in_channel: int = 1
    embed_dim: int = 96
    num_heads: int = 4
    mlp_ratio: int = 4
    pretrain_dropout: float = 0.1
    temporal_decoder_1_depth: int = 2
    temporal_decoder_2_depth: int = 2
    used_length: int = 288 * 7
    # Upstream DoP sets requires_grad=False without calling .eval() on pre_trained_model.
    # Keep False by default for 1:1 upstream parity; set True for deterministic frozen ablation.
    freeze_pretrain_eval: bool = False
    # GraphWaveNet backend hyperparameters
    backend_dropout: float = 0.3
    gcn_bool: bool = True
    addaptadj: bool = True
    aptinit: Optional[Any] = None
    backend_in_dim: int = 2
    residual_channels: int = 32
    dilation_channels: int = 32
    skip_channels: int = 256
    end_channels: int = 512
    kernel_size: int = 2
    blocks: int = 4
    layers: int = 2
    adj_mx_ori: Optional[Any] = None
    supports: Optional[Any] = None


# Verbatim dataset presets from hikvision-research/DoP @ eb3626a
DOP_DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
    "PEMS03": {
        "num_nodes": 358,
        "used_length": 288 * 3,
        "pretrain_batch_size": 8,
        "forecast_batch_size": 8,
        "pretrain_epochs": 150,
        "forecast_epochs": 200,
        "valid_num": 5237,
        "test_num": 5237,
        "paper_metrics": {"MAE": 14.01, "RMSE": 24.55, "MAPE": 0.1367},
    },
    "PEMS04": {
        "num_nodes": 307,
        "used_length": 288 * 7,
        "pretrain_batch_size": 8,
        "forecast_batch_size": 8,
        "pretrain_epochs": 150,
        "forecast_epochs": 200,
        "valid_num": 3394,
        "test_num": 3394,
        "paper_metrics": {"MAE": 17.51, "RMSE": 29.01, "MAPE": 0.1184},
    },
    "PEMS07": {
        "num_nodes": 883,
        "used_length": 288 * 7,
        "pretrain_batch_size": 2,
        "forecast_batch_size": 8,
        "pretrain_epochs": 150,
        "forecast_epochs": 200,
        "valid_num": 5640,
        "test_num": 5640,
        "paper_metrics": {"MAE": 17.77, "RMSE": 31.08, "MAPE": 0.0738},
    },
    "PEMS08": {
        "num_nodes": 170,
        "used_length": 288 * 7,
        "pretrain_batch_size": 8,
        "forecast_batch_size": 8,
        "pretrain_epochs": 150,
        "forecast_epochs": 200,
        "valid_num": 3566,
        "test_num": 3566,
        "paper_metrics": {"MAE": 12.46, "RMSE": 22.27, "MAPE": 0.0834},
    },
}
