"""DoP (Decoder-only Pre-training Enhancement, CIKM 2025) for BasicTS v1."""

from .arch.dop_arch import DoPForecastForForecasting, DoPPretrainForForecasting
from .arch.r07_arch import (
    R07CachedForecastForForecasting,
    R07OnlineForecastForForecasting,
    R07PretrainForForecasting,
)
from .config.dop_config import (
    DOP_DATASET_PRESETS,
    DoPForecastConfig,
    DoPPretrainConfig,
)
from .config.r07_config import (
    R07CachedForecastConfig,
    R07OnlineForecastConfig,
    R07PretrainConfig,
)
from .data import (
    DOP_SPLIT_COUNTS,
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    load_dop_adj,
)
from .protocol import (
    DoPForecastTaskFlow,
    DoPPretrainTaskFlow,
    DoPRescaleBeforeLossCallback,
    build_dop_forecast_config,
    build_dop_pretrain_config,
    dop_masked_mae,
    dop_masked_mape,
    dop_masked_rmse,
    evaluate_dop_global,
)
from .r07_protocol import (
    EXIT_DIVERGED,
    R07_ALL_STAGE1_ARCHS,
    R07_SPECTRAL_ARCHS,
    R07CachedForecastDataset,
    R07CachedForecastTaskFlow,
    R07DivergenceGuardCallback,
    R07OnlineForecastDataset,
    R07OnlineForecastTaskFlow,
    R07WarmupCosineLR,
    build_r07_cached_forecast_config,
    build_r07_online_forecast_config,
    build_r07_pretrain_config,
    extract_stage1_feature_cache,
    r07_pretrain_loss,
)

__all__ = [
    "DOP_DATASET_PRESETS",
    "DOP_SPLIT_COUNTS",
    "DoPForecastConfig",
    "DoPForecastDataset",
    "DoPForecastForForecasting",
    "DoPForecastTaskFlow",
    "DoPGlobalZScoreScaler",
    "DoPPretrainConfig",
    "DoPPretrainDataset",
    "DoPPretrainForForecasting",
    "DoPPretrainTaskFlow",
    "DoPRescaleBeforeLossCallback",
    "EXIT_DIVERGED",
    "R07CachedForecastConfig",
    "R07CachedForecastDataset",
    "R07CachedForecastForForecasting",
    "R07CachedForecastTaskFlow",
    "R07DivergenceGuardCallback",
    "R07OnlineForecastConfig",
    "R07OnlineForecastDataset",
    "R07OnlineForecastForForecasting",
    "R07OnlineForecastTaskFlow",
    "R07PretrainConfig",
    "R07PretrainForForecasting",
    "R07WarmupCosineLR",
    "R07_ALL_STAGE1_ARCHS",
    "R07_SPECTRAL_ARCHS",
    "build_dop_forecast_config",
    "build_dop_pretrain_config",
    "build_r07_cached_forecast_config",
    "build_r07_online_forecast_config",
    "build_r07_pretrain_config",
    "dop_masked_mae",
    "dop_masked_mape",
    "dop_masked_rmse",
    "evaluate_dop_global",
    "extract_stage1_feature_cache",
    "load_dop_adj",
    "r07_pretrain_loss",
]
