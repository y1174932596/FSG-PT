# 3-Seed Training Protocol, Checkpoint Selection, and Baseline Context-Truncation Rules

## 1. Exact 3-Seed Stage-1 & Stage-2 Commands

### Stage-1 Pre-Training (Unified 3L, 305,970 params, L_long = 2016)
```bash
# PEMS08 & PEMS04 (stride=1, 40 epochs, BF16)
python3 examples/forecasting/fsgpt_pems.py --dataset PEMS08 --stage pretrain --used-length 2016 --num-spa-layers 3 --train-stride 1 --pretrain-epochs 40 --batch-size 8 --seed 42 --bf16
python3 examples/forecasting/fsgpt_pems.py --dataset PEMS04 --stage pretrain --used-length 2016 --num-spa-layers 3 --train-stride 1 --pretrain-epochs 40 --batch-size 4 --seed 42 --bf16

# PEMS03 & PEMS07 (coprime stride=5 covering all 288 ToD x 7 DoW slots uniformly, 55 epochs, BF16)
python3 examples/forecasting/fsgpt_pems.py --dataset PEMS03 --stage pretrain --used-length 2016 --num-spa-layers 3 --train-stride 5 --pretrain-epochs 55 --batch-size 4 --seed 42 --bf16
python3 examples/forecasting/fsgpt_pems.py --dataset PEMS07 --stage pretrain --used-length 2016 --num-spa-layers 3 --train-stride 5 --pretrain-epochs 55 --batch-size 2 --seed 42 --bf16
```

### Stage-2 Downstream Forecasting (3 Seeds: {42, 43, 44})
```bash
for SEED in 42 43 44; do
  python3 examples/forecasting/fsgpt_pems.py --dataset <CITY> --stage forecast \
    --pretrain-ckpt <FROZEN_STAGE1_CKPT> --used-length 2016 --num-spa-layers 3 \
    --forecast-mode cached --train-cache-replicas 8 --use-conflict-gate \
    --conflict-aug-prob 0.15 --conflict-aug-mix 0.4,0.3,0.3 \
    --lr-schedule bs32_step --batch-size 32 --forecast-epochs 200 --seed $SEED --bf16
done
```

### Stage-2 Mismatch Augmentation Branch-Mixture Sensitivity (Exp 031 `t05–t07`, Seed 42)
```bash
# Uniform 33/33/33 (PEMS03 & PEMS08) and Joint-Only 100/0/0 (PEMS03)
python3 examples/forecasting/fsgpt_pems.py --dataset PEMS03 --stage forecast \
  --pretrain-ckpt <PEMS03_STAGE1_CKPT> --used-length 2016 --num-spa-layers 3 \
  --forecast-mode cached --train-cache-replicas 8 --use-conflict-gate \
  --conflict-aug-prob 0.15 --conflict-aug-mix 0.3333,0.3333,0.3334 \
  --lr-schedule bs32_step --batch-size 32 --forecast-epochs 200 --seed 42 --bf16

python3 examples/forecasting/fsgpt_pems.py --dataset PEMS03 --stage forecast \
  --pretrain-ckpt <PEMS03_STAGE1_CKPT> --used-length 2016 --num-spa-layers 3 \
  --forecast-mode cached --train-cache-replicas 8 --use-conflict-gate \
  --conflict-aug-prob 0.15 --conflict-aug-mix 1.0,0.0,0.0 \
  --lr-schedule bs32_step --batch-size 32 --forecast-epochs 200 --seed 42 --bf16
```

### Controlled Matched-Context (`L_long=2016`) & Matched-Compute `DoP_Opt` (FP32 Required)
Post-LN `DoP_Opt` (without QK-Norm/warmup) diverges or collapses to rank-1 in BF16 at `L_long=2016`, so stable Stage-1 training uses FP32 (`--no-bf16`), matching FSG-PT's RTX 3060 Stage-1 compute budget (`31 ep` on PEMS08 `s=1`; `43 ep` on PEMS03 `s=5`):
```bash
# PEMS08 (s=1, 31 ep FP32 S1 -> K=8 bs=32 200 ep S2)
python3 examples/forecasting/r07_pems.py --dataset PEMS08 --arch dop_opt --stage pretrain --used-length 2016 --train-stride 1 --batch-size 8 --pretrain-epochs 31 --seed 42 --no-bf16
python3 examples/forecasting/r07_pems.py --dataset PEMS08 --arch dop_opt --stage forecast --pretrain-ckpt <DOP_P08_S1_CKPT> --used-length 2016 --forecast-mode cached --train-cache-replicas 8 --lr-schedule bs32_step --batch-size 32 --forecast-epochs 200 --seed 42

# PEMS03 (s=5, 43 ep FP32 S1 -> K=8 bs=32 200 ep S2)
python3 examples/forecasting/r07_pems.py --dataset PEMS03 --arch dop_opt --stage pretrain --used-length 2016 --train-stride 5 --batch-size 4 --pretrain-epochs 43 --seed 42 --no-bf16
python3 examples/forecasting/r07_pems.py --dataset PEMS03 --arch dop_opt --stage forecast --pretrain-ckpt <DOP_P03_S1_CKPT> --used-length 2016 --forecast-mode cached --train-cache-replicas 8 --lr-schedule bs32_step --batch-size 32 --forecast-epochs 200 --seed 42
```

## 2. Checkpoint Selection Rule (Zero Test-Set Leakage)
- Every seed trains for 200 epochs with 6:2:2 chronological train/val/test splitting.
- At the end of each epoch, rescaled validation MAE (`null_val=0.0`) is evaluated strictly on the validation split, and the unique checkpoint minimizing validation MAE (`*_best_val_MAE.pt`) is saved.
- The test split is evaluated **once** at the end of training using `*_best_val_MAE.pt`.
- Across all 12 runs (4 cities x 3 seeds), `best_val_epoch` lies in epochs 190–200 on a flat terminal plateau (`val/MAE` std across epochs 181–200 is 0.0056–0.0086; gap between final epoch 200 and `best_val_MAE` is 0.0000–0.0183; see `data/checkpoint_selection_audit.csv`).

## 3. Published Baseline Long-Context Truncation Provenance
- **STEP (KDD'22)**: Full 7-day `L_long = 2016` across PEMS03/04/07/08 (per STEP & DoP Table 2).
- **STD-MAE (IJCAI'24)**: Original paper Table 2 uses `L_long = 864` on PEMS03/04/07 and `2016` on PEMS08; STD-MAE Table 4 explicitly reports that expanding to `2016` degrades PEMS03 (`13.80 -> 14.07`) and slightly changes PEMS07 (`18.65 -> 18.31`).
- **DoP (CIKM'25)**: Original paper Table 2 uses `L_long = 2016` on PEMS04/07/08 (identical to FSG-PT) and truncates only PEMS03 to `L_long = 864`. Our matched-compute & matched-context (`L_long = 2016`) FP32 `DoP_Opt` control directly evaluates `DoP_Opt` without truncation on PEMS03 (`s=5`) as well as PEMS08 (`s=1`).
- **AdaFre (AAAI'26)**: Uses a full-day `L_in = 288` input window (per AdaFre Section 4).
- **PeMS Dataset Collection Spans**: PEMS08 (Jul–Aug 2016, 62d), PEMS07 (May–Aug 2017, 98d), PEMS04 (Jan–Feb 2018, 59d), PEMS03 (Sep–Nov 2018, 91d). Each dataset spans 2–3 months within a single year; jointly they span three distinct years (2016–2018).
