"""Configuration dataclasses for Route-07 Stage-1 pretraining and cached GWNet Stage-2."""

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from basicts.configs import BasicTSModelConfig


@dataclass
class R07PretrainConfig(BasicTSModelConfig):
    """Route-07 Spectral-Framelet Stage-1 Next-Patch-Prediction config."""

    arch_name: str = "r7c_spa_framelet"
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
    target_lags: Optional[Tuple[int, ...]] = None
    adj_mx: Optional[Any] = None
    num_spa_layers: int = 2
    use_regime_gate: bool = False
    head_dropout: float = 0.0
    rep_reg_weight: float = 0.0
    tail_loss_weight: float = 1.0
    tail_steps: int = 288
    mask_unsupervised_last_anchor: bool = False


@dataclass
class R07CachedForecastConfig(BasicTSModelConfig):
    """Fixed verbatim DoP GraphWaveNet Stage-2 config consuming offline-cached H_P''."""

    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    num_nodes: int = 170
    output_len: int = 12
    hidden_dim: int = 96
    hidden_feature_dropout: float = 0.0
    hidden_modality_dropout: float = 0.0
    hidden_noise_std: float = 0.0
    hidden_mult_noise_std: float = 0.0
    use_conflict_gate: bool = False
    conflict_aug_prob: float = 0.0
    conflict_gate_mode: str = "legacy"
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
class R07OnlineForecastConfig(BasicTSModelConfig):
    """Fixed verbatim DoP GraphWaveNet Stage-2 config with online frozen Stage-1 backbone.

    Matches upstream DoPForecastConfig default freeze_pretrain_eval=False so the frozen
    Stage-1 encoder stays in .train() mode (stochastic dropout regularization) during
    Stage-2 training and automatically switches to .eval() during validation/testing.
    """

    arch_name: str = "r7c_spa_framelet"
    dataset_name: str = "PEMS08"
    dataset_dir: Optional[str] = None
    num_nodes: int = 170
    output_len: int = 12
    pre_trained_path: Optional[str] = ""
    patch_size: int = 12
    d_model: int = 96
    out_dim: int = 96
    lev: int = 1
    pretrain_dropout: float = 0.1
    used_length: int = 2016
    steps_per_day: int = 288
    use_bf16: bool = True
    anchors: Optional[Tuple[int, ...]] = None
    target_lags: Optional[Tuple[int, ...]] = None
    num_spa_layers: int = 2
    use_regime_gate: bool = False
    head_dropout: float = 0.0
    mask_unsupervised_last_anchor: bool = False
    freeze_pretrain_eval: bool = False
    hidden_feature_dropout: float = 0.0
    hidden_modality_dropout: float = 0.0
    hidden_noise_std: float = 0.0
    hidden_mult_noise_std: float = 0.0
    use_conflict_gate: bool = False
    conflict_aug_prob: float = 0.0
    conflict_gate_mode: str = "legacy"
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
