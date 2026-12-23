# FSG-PT: Framelet, Sparse-Periodic, and Gated Pre-Training for Traffic Forecasting

Official reproducibility repository for **FSG-PT** (*Framelet, Sparse-Periodic, and Gated Pre-Training for Traffic Forecasting*).

## Overview

FSG-PT is a parameter-compact, node-agnostic two-stage pre-training framework for spatio-temporal traffic forecasting:

1. **Dual-Domain Spectral-Framelet Backbone (Stage-1)**: Replaces Welch PSD preprocessing and dense attention with patch-local causal `rFFT`/`irFFT` I/O interleaved with single-matmul, node-agnostic Haar graph framelet mixing (`305,970` parameters in 3L, `-36.2%` vs. DoP; `212,414` in 2L-Lite).
2. **Causal Sparse Periodic Attention (SPA)**: Prunes `89.6%` of weekly attention edges along `M = 11` physically aligned local and daily lags (`{0,1,2,3,4, 23,24, 47,48, 71, 143}`), reducing attention cost from `O(N P^2 D)` to `O(N P M D)` and enabling full 7-day contexts (`L_long = 2016`) across all road networks without truncation.
3. **Stage-2 `K=8` Stochastic Caching & Conflict-Aware Fusion Gate**: Caches `K = 8` `.train()` Stage-1 replicas offline (`4.8x` Stage-2 speedup) and applies an end-to-end learned 256-channel deadzone gate (`2,048` parameters) before an unmodified 8-layer GraphWaveNet backbone.

## Repository Structure

```text
FSG-PT/
├── code/
│   ├── FSGPT/                              # Complete Stage-1 (FSGPTPretrainCore) & Stage-2 (ConflictAwareFusionGate + GWNet)
│   └── DoP/                                # Data loaders (6:2:2 split, DoPGlobalZScoreScaler), GWNet backend, DoP_Opt baseline
├── scripts/
│   ├── fsgpt_pems.py                       # Unified Stage-1 / Stage-2 CLI launcher for FSG-PT
│   ├── r07_pems.py                         # Launcher for controlled matched-compute DoP_Opt comparisons
│   ├── eval_float64.py                     # Standalone (numpy-only) IEEE-754 float64 rescaled evaluator (null_val=0.0)
│   └── run_local_proofs.py                 # Reproducible audit script (deployment latency, 3-seed slices, shocks, plateau)
├── tests/
│   └── test_fsgpt_v1_parity.py             # Bit-exact architecture & protocol parity tests
├── data/                                   # Structured CSV/JSON outputs backing every table in the paper
│   ├── checkpoint_selection_audit.csv      # 12-run validation-only checkpoint selection & terminal plateau audit (Table 2B)
│   ├── exp031_augmix_and_fp32_probe.csv    # Matched-compute FP32 DoP_Opt (Table 2A) & mixture sensitivity ablations (Table 3)
│   ├── stage1_and_gate_3seed.csv           # Full-test Stage-1 representation health & 3-seed gate stats (Table 4A)
│   ├── multiseed_mechanism_diagnostics.csv # 3-seed regime-shift, sensor-drift, and skip_convs diagnostics (Table 4B)
│   ├── independent_shock_eval.csv          # Unseen non-swap physical shock tests on steady 2016 PEMS08 (Table 5B)
│   └── inference_latency_vram.csv          # Deployment inference VRAM & latency profiling on RTX 4060 8GB (Table 6)
├── metadata/
│   └── fsg-pt-v1.0-manifest.json           # Frozen checkpoint SHA256 ledger and configuration provenance
├── PROTOCOL_AND_TRUNCATION_RULES.md        # Exact 3-seed / matched-compute CLI commands & baseline truncation rules
└── LICENSE                                 # MIT License
```

## Main Benchmark Results (12-Step Forecasting, Rescaled MAE / RMSE / MAPE%)

| Model | PEMS03 | PEMS04 | PEMS07 | PEMS08 |
|---|---|---|---|---|
| GraphWaveNet | 14.71 / 25.32 / 16.31 | 18.78 / 30.17 / 13.38 | 20.46 / 33.45 / 8.77 | 14.57 / 23.49 / 9.46 |
| STEP (+GWNet) | 14.22 / 24.55 / 14.42 | 18.20 / 29.71 / 12.48 | 19.32 / 32.19 / 8.12 | 14.00 / 23.41 / 9.50 |
| STD-MAE (+GWNet) | 13.80 / 24.43 / 13.96 | 17.80 / 29.25 / 11.97 | 18.65 / 31.44 / 7.84 | 13.44 / 22.47 / 8.76 |
| DoP (+GWNet) | 14.01 / 24.55 / 13.67 | **17.51** / **29.01** / **11.84** | 17.77 / 31.08 / 7.38 | 12.46 / 22.27 / 8.34 |
| **FSG-PT (3L, 3-seed mean)** | **13.76** / **24.34** / **13.22** | 17.58 / 29.14 / 11.96 | **17.67** / **30.92** / **7.28** | **12.38** / **21.96** / **8.20** |

Controlled matched-context (`L_long = 2016`), matched Stage-1 RTX 3060 compute, and identical Stage-2 (`K = 8, bs = 32, 200 ep`) comparison against stably trainable FP32 `DoP_Opt`:

| Dataset (`stride`) | Model (S1 Precision) | S1 Params | S1 Wall (Train) | MAE | RMSE | MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| PEMS08 (`s=1`) | `DoP_Opt` (FP32, `s42`) | 479,724 | 4.60h (4.01h) | 12.39 | 22.12 | 8.22 |
| PEMS08 (`s=1`) | **FSG-PT (3L, BF16, 3s / `s42`)** | **305,970** | 4.64h (3.69h) | **12.38 / 12.38** | **21.96 / 21.95** | **8.20 / 8.18** |
| PEMS03 (`s=5`) | `DoP_Opt` (FP32, `s42`) | 479,724 | 6.30h (3.75h) | 14.01 | 24.55 | 13.62 |
| PEMS03 (`s=5`) | **FSG-PT (3L, BF16, 3s / `s42`)** | **305,970** | **4.23h (3.39h)** | **13.76 / 13.72** | **24.34 / 24.01** | **13.22 / 13.16** |

## Quick Verification

### 1. Standalone `float64` Rescaled Masked Evaluation (`numpy`-only)

```bash
python3 scripts/eval_float64.py --pred prediction.npy --target targets.npy --null-val 0.0
# Multi-seed aggregation (ddof=1):
python3 scripts/eval_float64.py --pred-list s42/prediction.npy s43/prediction.npy s44/prediction.npy --target targets.npy
```

### 2. Training & Evaluation Protocol

Full Stage-1 pre-training, 3-seed Stage-2 forecasting, mixture-sensitivity ablation, and matched-compute FP32 `DoP_Opt` CLI commands—together with checkpoint selection rules and published baseline truncation provenance—are documented in [`PROTOCOL_AND_TRUNCATION_RULES.md`](PROTOCOL_AND_TRUNCATION_RULES.md).

Note: `code/FSGPT/` and `code/DoP/` integrate with [BasicTS](https://github.com/GestaltCogTeam/BasicTS) v1 runtime modules (`basicts.{runners,data,scaler,utils}`) and standard PyTorch 2.1+.

## License

Released under the [MIT License](LICENSE).
