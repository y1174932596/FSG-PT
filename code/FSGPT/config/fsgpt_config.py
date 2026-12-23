"""Configuration dataclasses for FSG-PT v1.0.0 Stage-1 pretraining and Stage-2 forecasting."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from basicts.configs import BasicTSModelConfig


@dataclass
class FSGPTPretrainConfig(BasicTSModelConfig):
    """FSG-PT v1.0.0 Stage-1 Next-Patch-Prediction config (defaults = frozen v1.0 3L-Lite 306K)."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    patch_size: int = 12
    d_model: int = 96
    out_dim: int = 96
    lev: int = 1
    dropout: float = 0.1
    used_length: int = 2016
    steps_per_day: int = 288
    use_bf16: bool = True
    anchors: Optional[Tuple[int, ...]] = None
    adj_mx: Optional[Any] = None
    num_spa_layers: int = 3
    head_dropout: float = 0.1
    rep_reg_weight: float = 0.5
    tail_loss_weight: float = 2.5
    tail_steps: int = 288
    mask_unsupervised_last_anchor: bool = True


@dataclass
class FSGPTCachedForecastConfig(BasicTSModelConfig):
    """FSG-PT v1.0.0 Stage-2 config consuming offline K-replica cached H_P'' + y_prior."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    num_nodes: int = 170
    output_len: int = 12
    hidden_dim: int = 96
    hidden_feature_dropout: float = 0.0
    hidden_modality_dropout: float = 0.0
    hidden_noise_std: float = 0.0
    hidden_mult_noise_std: float = 0.0
    use_conflict_gate: bool = True
    conflict_aug_prob: float = 0.15
    conflict_aug_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3)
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
    supports: Optional[Any] = None


@dataclass
class FSGPTOnlineForecastConfig(BasicTSModelConfig):
    """FSG-PT v1.0.0 Stage-2 config running frozen Stage-1 backbone online + GraphWaveNet."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    num_nodes: int = 170
    output_len: int = 12
    pre_trained_path: Optional[str] = ""
    allow_cross_city_load: bool = False
    patch_size: int = 12
    d_model: int = 96
    out_dim: int = 96
    lev: int = 1
    pretrain_dropout: float = 0.1
    used_length: int = 2016
    steps_per_day: int = 288
    use_bf16: bool = True
    anchors: Optional[Tuple[int, ...]] = None
    num_spa_layers: int = 3
    head_dropout: float = 0.1
    mask_unsupervised_last_anchor: bool = True
    freeze_pretrain_eval: bool = False
    hidden_feature_dropout: float = 0.0
    hidden_modality_dropout: float = 0.0
    hidden_noise_std: float = 0.0
    hidden_mult_noise_std: float = 0.0
    use_conflict_gate: bool = True
    conflict_aug_prob: float = 0.15
    conflict_aug_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3)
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
