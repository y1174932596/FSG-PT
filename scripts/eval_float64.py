#!/usr/bin/env python3
"""Standalone, self-contained float64 rescaled evaluation script for FSG-PT (BDEIM 2026 Artifact).

Exact evaluation protocol (aligned with BasicTS v1 and DoP CIKM'25):
  - All predictions and targets are evaluated on the rescaled original traffic flow scale.
  - Zero-valued ground-truth entries (missing sensor readings) are masked out (null_val = 0.0).
  - Metrics are accumulated in IEEE 754 float64 precision over all 12 horizons (5-60 min)
    and individually at horizons 3 (15 min), 6 (30 min), and 12 (60 min).
  - Multi-seed summaries compute sample mean and sample std (ddof=1) across seeds {42, 43, 44},
    where each seed evaluates the unique checkpoint minimizing validation MAE (best_val_MAE.pt).

Usage:
  python3 eval_float64.py --pred prediction.npy --target targets.npy
  python3 eval_float64.py --pred-list s42/prediction.npy s43/prediction.npy s44/prediction.npy --target targets.npy
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np


def masked_metrics_float64(
    pred: np.ndarray,
    target: np.ndarray,
    null_val: float = 0.0,
) -> Dict[str, float]:
    """Compute masked MAE, RMSE, and MAPE (%) in float64 precision."""
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if p.ndim == 4 and p.shape[-1] == 1:
        p = p[..., 0]
    if y.ndim == 4 and y.shape[-1] == 1:
        y = y[..., 0]
    if p.shape != y.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape} vs target={y.shape}")

    mask = ~np.isnan(y) if math.isnan(null_val) else (y != null_val)
    if not np.any(mask):
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE_pct": float("nan"), "valid_entries": 0}

    p_m = p[mask]
    y_m = y[mask]
    abs_err = np.abs(p_m - y_m)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((p_m - y_m) ** 2)))
    mape_pct = float(np.mean(abs_err / np.abs(y_m)) * 100.0)
    return {
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "MAPE_pct": round(mape_pct, 4),
        "valid_entries": int(mask.sum()),
    }


def evaluate_prediction(pred: np.ndarray, target: np.ndarray, null_val: float = 0.0) -> Dict[str, Dict[str, float]]:
    out = {"overall": masked_metrics_float64(pred, target, null_val=null_val)}
    if pred.ndim >= 2 and pred.shape[1] >= 12:
        for h in (1, 3, 6, 12):
            out[f"horizon_{h}"] = masked_metrics_float64(pred[:, h - 1], target[:, h - 1], null_val=null_val)
    return out


def summarize_multiseed(per_seed: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for metric in ("MAE", "RMSE", "MAPE_pct"):
        vals = np.asarray([r["overall"][metric] for r in per_seed], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary[metric] = {
            "mean": round(mean, 4),
            "std_ddof1": round(std, 4),
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="FSG-PT exact float64 rescaled masked evaluator (null_val=0.0).")
    ap.add_argument("--pred", type=str, default=None, help="Path to single prediction.npy [T, 12, N].")
    ap.add_argument("--pred-list", nargs="+", default=None, help="Paths to multiple seed prediction.npy files.")
    ap.add_argument("--target", type=str, required=True, help="Path to rescaled targets.npy [T, 12, N].")
    ap.add_argument("--null-val", type=float, default=0.0, help="Masked missing value (default: 0.0).")
    args = ap.parse_args()

    pred_paths = args.pred_list or ([args.pred] if args.pred else [])
    if not pred_paths:
        ap.error("Provide --pred or --pred-list")

    target = np.load(Path(args.target), mmap_mode="r")
    per_seed = []
    for p_str in pred_paths:
        pred = np.load(Path(p_str), mmap_mode="r")
        res = evaluate_prediction(pred, target, null_val=args.null_val)
        res["pred_file"] = str(p_str)
        per_seed.append(res)

    payload = {
        "null_val": args.null_val,
        "precision": "float64",
        "num_seeds": len(per_seed),
        "runs": per_seed,
    }
    if len(per_seed) > 1:
        payload["multiseed_summary"] = summarize_multiseed(per_seed)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
