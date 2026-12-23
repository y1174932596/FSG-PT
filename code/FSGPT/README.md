# FSG-PT v1.0.0 — Framelet–Sparse-Periodic–Gated Pre-Training

Standalone BasicTS v1 implementation of **FSG-PT v1.0.0**, extracted cleanly from the frozen exploration baseline (`model/fsg-pt-v1.0-r07-archive` @ commit `12d9504`) with bit-exact forward and `strict=True` checkpoint parity.

## Architecture Summary (`v1.0.0`, 306K Stage-1 Params · Node-Agnostic)

1. **Dual-Domain Patch-rFFT & Haar Framelet Stem** (`PatchSpectralFrameletStem`): patch-local orthogonal `rFFT` + 1-order tight Haar graph framelet + shared complex phase shift + `Raw Patch Bypass (12-dim)` + small-scale `ToD/DoW` (`std=0.02`) + `0.1 * Sin` + `Post-Add LN`.
2. **Interleaved Temporal-Spatial Backbone** (`SPA1 -> Mix1 -> SPA2 -> Mix2 -> SPA3`):
   - **Sparse Periodic Attention (`CausalSparsePeriodicAttentionLayer`)**: strictly causal $O(N \cdot P \cdot M)$ periodic anchors ($M=11$, `lag=167` masked via `mask_unsupervised_last_anchor=True`), bias-free Cosine QK-Norm (`logit_scale <= 20`).
   - **Haar Spatial Framelet Mixing (`SpatialFrameletMix`)**: single-matmul $A_{\text{norm}} X$ low/high-pass spatial propagation with zero per-node parameters.
3. **Affine-Free Output & Dual-Domain Head** (`SpectralTimeNextPatchHead`): affine-free `LayerNorm` + `irFFT + Time Linear` head, trained with tail-weighted NPP MAE (`2.5x` on last 288 steps) + supervised-only VICReg anti-collapse regularization (`0.5`).
4. **Stage-2 Conflict-Aware Fusion Gate & K=8 Decoupling** (`ConflictAwareFusionGate`, `FSGPTCachedGraphWaveNetCore`): unmodified 8-layer `GraphWaveNet`, `K=8` `.train()` stochastic feature replicas (`(H_P'', y_prior)`), 256-channel causal 5–10 min boundary deadzone decay gate + `p=0.15` mismatch augmentation.

## Quick Start

```bash
# Stage-1 pretraining + Stage-2 forecasting (defaults = exact FSG-PT v1.0.0)
python examples/forecasting/fsgpt_pems.py --dataset PEMS08 --stage both --gpus 0

# Lightweight v1.0-lite variant (2L-Lite, 213K params)
python examples/forecasting/fsgpt_pems.py --dataset PEMS08 --num-spa-layers 2 --stage both --gpus 0

# Zero-shot cross-city transfer (load PEMS07 Stage-1 checkpoint directly on PEMS08)
python examples/forecasting/fsgpt_pems.py --dataset PEMS08 --stage forecast \
  --pretrain-ckpt <path/to/pems07_best_val_MAE.pt> --allow-cross-city-load --gpus 0

# Run parity & checkpoint verification tests
python -m unittest tests/test_fsgpt_v1_parity.py -v
```

## Versioning Policy

- **Frozen v1.0.0**: Do not mutate default v1.0.0 math/behavior on `dev`. Future architectural revisions (e.g., cross-branch `his_gate` for `PIT-D14`) must develop on a new branch (`exp/fsg-pt-v1.1-*`) and bump `MODEL_VERSION`.
- **Legacy `DoP/r07_*`**: Retained read-only under `src/basicts/models/DoP/` so historical scripts in `paper-project/experiments/020–028` remain reproducible without broken imports.
