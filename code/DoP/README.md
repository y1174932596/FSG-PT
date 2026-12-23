# DoP (CIKM 2025) — BasicTS v1 Lossless Port

Port of [hikvision-research/DoP](https://github.com/hikvision-research/DoP) (`main @ eb3626a`, *Decoder-only Pre-training Enhancement for Spatio-temporal Traffic Forecasting*, CIKM 2025) to BasicTS v1.1.0.

## Key Design Guarantees (Lossless Scaffolding Replacement)

1. **Zero-copy `basicts_v1` data loading**: `DoPPretrainDataset` and `DoPForecastDataset` read directly from read-only `datasets/<PEMS0X>/{train,val,test}_{data,timestamps}.npy` and `adj_mx.pkl`, concatenating the contiguous sequence in memory and reconstructing DoP's exact cross-boundary window indices (`PEMS08` `val=test=3566`, `PEMS03` `val=test=5237`), exact scaler cutoff (`train_index[-1][1]`), integer `dow` (`round(ts[:, 1] * 7)`), and early `<2016` zero mask (`max_input_diff = 0.0`).
2. **Exact rescaled-space loss & gradient clipping**: `DoPRescaleBeforeLossCallback` rescales predictions and targets prior to `dop_masked_mae`, `CurriculumLearning`, and `GradientClipping`, matching upstream `BaseTimeSeriesForecastingRunner` loss magnitude and clip thresholds 1:1.
3. **Cross-framework checkpoint compatibility**: `DoPForecastForForecasting` loads both BasicTS v1 (`core.*`) and upstream DoP (`*.pt`) pretraining checkpoints with `strict=True`.
4. **No per-epoch redundant test pass by default**: Following BasicTS v1 convention, full test evaluation runs once after training on `best_val_MAE` (`eval_after_train=True`); pass `--eval-every-epoch` when per-epoch test curves are required.

## Quick Start

```bash
# Run Stage-1 pretraining + Stage-2 forecasting on PEMS08
python examples/forecasting/dop_pems.py --dataset PEMS08 --stage both --gpus 0

# Run 1:1 numerical parity verification against upstream DoP
python tests/verify_dop_migration.py
```

## Archival Notice for `r07_*` Modules

The `r07_*` exploration modules inside this directory (`arch/r07_*.py`, `config/r07_config.py`, `r07_protocol.py`, and `examples/forecasting/r07_pems.py`) are **frozen read-only** at `model/fsg-pt-v1.0-r07-archive` (`12d9504`) to preserve exact reproducibility for historical experiments `020`–`028`. For all new FSG-PT v1.0.0 runs and future iterations, use the standalone package `src/basicts/models/FSGPT/` and `examples/forecasting/fsgpt_pems.py`.
