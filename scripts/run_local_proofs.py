#!/usr/bin/env python3
"""BDEIM 2026 Rebuttal — Local Zero-Training Diagnostic Proof Suite (RTX 4060 / CPU).

Produces four reproducible, zero-training evidence packages directly from frozen
FSG-PT v1.0.0 checkpoints (models/fsg-pt-v1.0/manifest.json) and existing logs:
  1. latency      -> R2-C2: Deployment inference latency (ms) & peak inference VRAM (bs=1, bs=32)
  2. diagnostics  -> R2-C3: 3-seed mean +/- std & [min, max] for all text-asserted regime/mechanism claims
  3. shocks       -> R2-C4: Unseen non-swap synthetic holiday & drift shocks on steady PEMS08 (real S1+S2)
  4. audit        -> R2-C5: Checkpoint selection protocol & validation plateau stability audit (12 runs)

Outputs are written under fsg-pt-paper/variants/bdeim2026/rebuttal/data/.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REBUTTAL_DIR = SCRIPT_DIR.parent
DATA_OUT = REBUTTAL_DIR / "data"
PAPER_ROOT = SCRIPT_DIR.parents[4]
BASICTS_SRC = (PAPER_ROOT.parent / "paper-reference-projects" / "BasicTS" / "src").resolve()
DATASETS_ROOT = (PAPER_ROOT / "datasets" / "basicts_v1").resolve()
MANIFEST_PATH = PAPER_ROOT / "models" / "fsg-pt-v1.0" / "manifest.json"

if str(BASICTS_SRC) not in sys.path:
    sys.path.insert(0, str(BASICTS_SRC))

from basicts.models.DoP import (
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    R07PretrainConfig,
    R07PretrainForForecasting,
)
from basicts.models.DoP.arch.r07_core import compute_representation_rank_stats
from basicts.models.DoP.data import load_dop_adj
from basicts.models.FSGPT import (
    FSGPT_DATASET_PRESETS,
    FSGPTCachedForecastConfig,
    FSGPTCachedForecastForForecasting,
    FSGPTPretrainConfig,
    FSGPTPretrainForForecasting,
    load_fsgpt_stage1_state_dict,
)
from basicts.models.DoP.arch.core import GraphWaveNet


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def masked_metrics_f64(pred: np.ndarray, tgt: np.ndarray) -> Dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(tgt, dtype=np.float64)
    mask = y != 0.0
    if not np.any(mask):
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE_pct": float("nan")}
    diff = np.abs(p[mask] - y[mask])
    return {
        "MAE": round(float(diff.mean()), 6),
        "RMSE": round(float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2))), 6),
        "MAPE_pct": round(float(np.mean(diff / np.abs(y[mask])) * 100.0), 4),
    }


def summarize_seeds(vals: List[float], digits: int = 4) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "mean": round(mean, digits),
        "std": round(std, digits),
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
        "values": [round(float(x), digits) for x in arr],
        "fmt": f"{mean:.{digits}f} ± {std:.{digits}f}",
    }


def load_manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_artifact_path(rel_path: str) -> Path:
    """Resolve checkpoint/prediction path on either local WSL (remote_final/cloud-gpu) or remote cloud-gpu."""
    p_local = PAPER_ROOT / rel_path
    if p_local.exists():
        return p_local
    alt = rel_path.replace("raw_logs/remote_final/cloud-gpu/full_runs/", "raw_logs/full_runs/")
    p_remote = PAPER_ROOT / alt
    if p_remote.exists():
        return p_remote
    return p_local


def load_stage2_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    obj = torch.load(ckpt_path, map_location="cpu")
    sd = obj.get("model_state_dict", obj) if isinstance(obj, dict) else obj
    # Normalize any legacy prefix if needed
    return sd


def build_stage2_model_from_ckpt(city: str, ckpt_path: Path, use_conflict_gate: bool = True, dev: torch.device = torch.device("cpu")) -> FSGPTCachedForecastForForecasting:
    ds_dir = str((DATASETS_ROOT / city).resolve())
    num_nodes = int(FSGPT_DATASET_PRESETS[city]["num_nodes"])
    cfg = FSGPTCachedForecastConfig(
        dataset_name=city,
        dataset_dir=ds_dir,
        num_nodes=num_nodes,
        use_conflict_gate=use_conflict_gate,
        conflict_aug_prob=0.0,
    )
    model = FSGPTCachedForecastForForecasting(cfg)
    sd = load_stage2_state_dict(ckpt_path)
    # Handle legacy R07CachedForecastForForecasting state_dict keys (identical module tree under `core.`)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch loading {ckpt_path}: missing={missing}, unexpected={unexpected}")
    model.to(dev).eval()
    return model


def extract_weight_norms(ckpt_path: Path) -> Dict[str, float]:
    sd = load_stage2_state_dict(ckpt_path)
    skip_sq = fc_his_sq = fc_per_sq = 0.0
    for k, v in sd.items():
        if not torch.is_tensor(v) or not k.endswith(".weight"):
            continue
        vf = v.float()
        if "skip_convs" in k:
            skip_sq += float(vf.pow(2).sum().item())
        elif "fc_his" in k:
            fc_his_sq += float(vf.pow(2).sum().item())
        elif "fc_per" in k:
            fc_per_sq += float(vf.pow(2).sum().item())
    return {
        "skip_convs_l2": round(math.sqrt(skip_sq), 4),
        "fc_his_l2": round(math.sqrt(fc_his_sq), 4),
        "fc_per_l2": round(math.sqrt(fc_per_sq), 4),
    }


def load_city_targets_and_drift(city: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    ds_dir = str((DATASETS_ROOT / city).resolve())
    tr = DoPForecastDataset(dataset_name=city, mode="train", data_file_path=ds_dir)
    te = DoPForecastDataset(dataset_name=city, mode="test", data_file_path=ds_dir)
    tr_arr = np.asarray(tr.data, dtype=np.float64)
    tr_raw = tr_arr[:, :, 0] if tr_arr.ndim == 3 else tr_arr
    n_te = len(te)
    num_nodes = tr_raw.shape[1]
    full_flow = np.asarray(te._full_flow, dtype=np.float32)
    targets = np.empty((n_te, 12, num_nodes), dtype=np.float32)
    for i, (_, s1, s2) in enumerate(te.indices):
        targets[i] = full_flow[s1:s2]
    tr_mean = tr_raw.mean(axis=0)
    te_mean = targets[:, 0, :].astype(np.float64).mean(axis=0)
    rel_shift = np.abs(te_mean - tr_mean) / np.maximum(tr_mean, 1e-6)
    drift_mask = rel_shift > 0.15
    info = {
        "dataset": city,
        "num_nodes": int(num_nodes),
        "num_test": int(n_te),
        "n_days": int(math.ceil(n_te / 288)),
        "n_stable": int((~drift_mask).sum()),
        "n_drift": int(drift_mask.sum()),
    }
    del tr, te, tr_raw
    gc.collect()
    return targets, drift_mask, info


# =============================================================================
# PART 1: DEPLOYMENT INFERENCE LATENCY & PEAK INFERENCE VRAM (R2-C2)
# =============================================================================
def _time_cuda_callable(fn, warmup: int, timed: int, dev: torch.device) -> Tuple[float, float, float, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times_ms: List[float] = []
        for _ in range(timed):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            fn()
            e_ev.record()
            torch.cuda.synchronize(dev)
            times_ms.append(float(s_ev.elapsed_time(e_ev)))
    peak_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
    peak_res = float(torch.cuda.max_memory_reserved(dev) / (1024 ** 2))
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(arr.mean()), float(np.median(arr)), float(np.percentile(arr, 95)), peak_alloc, peak_res


def run_part_latency(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [PART 1] Deployment Inference Latency & Peak Inference VRAM ===", flush=True)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    rows: List[Dict[str, Any]] = []

    for city in ["PEMS08", "PEMS04", "PEMS03", "PEMS07"]:
        ds_dir = str((DATASETS_ROOT / city).resolve())
        num_nodes = int(FSGPT_DATASET_PRESETS[city]["num_nodes"])
        adj_dt, _ = load_dop_adj(city, adj_type="doubletransition", dataset_dir=ds_dir)
        supports = [torch.tensor(mat, device=dev, dtype=torch.float32) for mat in adj_dt]

        for bs in [1, 32]:
            warmup = 15 if bs == 1 else 10
            timed = 60 if bs == 1 else 30

            # Real shaped tensors
            x_short = torch.randn(bs, 12, num_nodes, device=dev, dtype=torch.float32)
            ts_short = torch.rand(bs, 12, 2, device=dev, dtype=torch.float32)
            h_cached = torch.randn(bs, num_nodes, 96, device=dev, dtype=torch.float32)
            per_flow = torch.randn(bs, 12, num_nodes, device=dev, dtype=torch.float32)
            his_prior = torch.randn(bs, 12, num_nodes, device=dev, dtype=torch.float32)
            valid = torch.ones(bs, dtype=torch.bool, device=dev)

            # 1) Stage-2 DoP-style GraphWaveNet (NoGate) vs FSG-PT (GWNet + ConflictGate)
            for gated, label in [(False, "Stage2_DoP_GWNet_NoGate"), (True, "Stage2_FSGPT_GWNet+Gate")]:
                cfg_s2 = FSGPTCachedForecastConfig(
                    dataset_name=city, dataset_dir=ds_dir, num_nodes=num_nodes,
                    use_conflict_gate=gated, conflict_aug_prob=0.0,
                )
                m_s2 = FSGPTCachedForecastForForecasting(cfg_s2).to(dev).eval()
                mean_ms, p50_ms, p95_ms, alloc_mib, res_mib = _time_cuda_callable(
                    lambda: m_s2(x_short, ts_short, h_cached, per_flow, his_prior, valid), warmup, timed, dev
                )
                rows.append({
                    "dataset": city, "num_nodes": num_nodes, "batch_size": bs,
                    "component": label, "used_length": 12, "dtype": "FP32",
                    "params": int(sum(p.numel() for p in m_s2.parameters())),
                    "mean_ms_batch": round(mean_ms, 3), "p50_ms_batch": round(p50_ms, 3), "p95_ms_batch": round(p95_ms, 3),
                    "ms_per_window": round(mean_ms / bs, 3),
                    "peak_alloc_mib": round(alloc_mib, 2), "peak_res_mib": round(res_mib, 2),
                })
                del m_s2
                torch.cuda.empty_cache()

            # 2) Stage-1 Inference (BF16): run at bs=1 (online single-window deployment) and bs=4 (mini-batch)
            # Skip bs=32 on L=2016 to prevent Windows WDDM shared-RAM paging on 8GB laptop GPU.
            if bs == 1:
                s1_batches = [1, 4]
            else:
                s1_batches = []
            s1_specs = [
                ("Stage1_DoP_Opt_L2016", "dop_opt", 0, 2016),
                ("Stage1_FSGPT_3L_L2016", "fsgpt", 3, 2016),
                ("Stage1_FSGPT_Lite2L_L2016", "fsgpt", 2, 2016),
            ]
            if city == "PEMS03":
                s1_specs.insert(1, ("Stage1_DoP_Opt_L864_native", "dop_opt", 0, 864))

            for s1_bs in s1_batches:
                for label, kind, n_layers, ulen in s1_specs:
                    try:
                        x_long = torch.randn(s1_bs, ulen, num_nodes, device=dev, dtype=torch.float32)
                        ts_long = torch.rand(s1_bs, ulen, 2, device=dev, dtype=torch.float32)
                        if kind == "fsgpt":
                            cfg_s1 = FSGPTPretrainConfig(
                                dataset_name=city, dataset_dir=ds_dir, used_length=ulen,
                                num_spa_layers=n_layers, use_bf16=True,
                            )
                            m_s1 = FSGPTPretrainForForecasting(cfg_s1).to(dev).eval()
                            call_fn = lambda: m_s1.encode_last_patch_with_prior(x_long, ts_long)
                        else:
                            cfg_s1 = R07PretrainConfig(
                                arch_name="dop_opt", dataset_name=city, dataset_dir=ds_dir,
                                used_length=ulen, use_bf16=True,
                            )
                            m_s1 = R07PretrainForForecasting(cfg_s1).to(dev).eval()
                            call_fn = lambda: m_s1.encode_last_patch(x_long, ts_long)
                        params = int(sum(p.numel() for p in m_s1.parameters()))
                        mean_ms, p50_ms, p95_ms, alloc_mib, res_mib = _time_cuda_callable(
                            call_fn, 8, 20, dev
                        )
                        rows.append({
                            "dataset": city, "num_nodes": num_nodes, "batch_size": s1_bs,
                            "component": label, "used_length": ulen, "dtype": "BF16",
                            "params": params,
                            "mean_ms_batch": round(mean_ms, 3), "p50_ms_batch": round(p50_ms, 3), "p95_ms_batch": round(p95_ms, 3),
                            "ms_per_window": round(mean_ms / s1_bs, 3),
                            "peak_alloc_mib": round(alloc_mib, 2), "peak_res_mib": round(res_mib, 2),
                        })
                        del m_s1, x_long, ts_long
                    except RuntimeError as exc:
                        rows.append({
                            "dataset": city, "num_nodes": num_nodes, "batch_size": s1_bs,
                            "component": label, "used_length": ulen, "dtype": "BF16",
                            "params": None,
                            "mean_ms_batch": None, "p50_ms_batch": None, "p95_ms_batch": None,
                            "ms_per_window": None, "peak_alloc_mib": None, "peak_res_mib": None,
                            "error": str(exc).splitlines()[0],
                        })
                    torch.cuda.empty_cache()

            del x_short, ts_short, h_cached, per_flow, his_prior, valid
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  [latency] {city} done.", flush=True)

    # Derive end-to-end online (bs=1) summary per city
    e2e_summary: Dict[str, Any] = {}
    lookup = {(r["dataset"], r["batch_size"], r["component"]): r for r in rows}
    for city in ["PEMS08", "PEMS04", "PEMS03", "PEMS07"]:
        s2_nogate = lookup[(city, 1, "Stage2_DoP_GWNet_NoGate")]
        s2_gate = lookup[(city, 1, "Stage2_FSGPT_GWNet+Gate")]
        s1_dop = lookup[(city, 1, "Stage1_DoP_Opt_L2016")]
        s1_3l = lookup[(city, 1, "Stage1_FSGPT_3L_L2016")]
        s1_2l = lookup[(city, 1, "Stage1_FSGPT_Lite2L_L2016")]
        e2e_summary[city] = {
            "bs1_gate_overhead_ms": round(s2_gate["mean_ms_batch"] - s2_nogate["mean_ms_batch"], 3),
            "bs1_s2_fsgpt_ms": s2_gate["mean_ms_batch"],
            "bs1_s2_fsgpt_vram_mib": s2_gate["peak_alloc_mib"],
            "bs1_e2e_dop_opt_ms": round(s1_dop["mean_ms_batch"] + s2_nogate["mean_ms_batch"], 3),
            "bs1_e2e_dop_opt_vram_mib": round(max(s1_dop["peak_alloc_mib"], s2_nogate["peak_alloc_mib"]), 2),
            "bs1_e2e_fsgpt_3l_ms": round(s1_3l["mean_ms_batch"] + s2_gate["mean_ms_batch"], 3),
            "bs1_e2e_fsgpt_3l_vram_mib": round(max(s1_3l["peak_alloc_mib"], s2_gate["peak_alloc_mib"]), 2),
            "bs1_e2e_fsgpt_2l_ms": round(s1_2l["mean_ms_batch"] + s2_gate["mean_ms_batch"], 3),
            "bs1_e2e_fsgpt_2l_vram_mib": round(max(s1_2l["peak_alloc_mib"], s2_gate["peak_alloc_mib"]), 2),
            "bs1_amortized_hourly_s1_plus_s2_3l_ms": round(s1_3l["mean_ms_batch"] / 12.0 + s2_gate["mean_ms_batch"], 3),
        }

    payload = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "rows": rows,
        "bs1_e2e_summary": e2e_summary,
    }
    write_json(DATA_OUT / "inference_latency_vram.json", payload)
    write_csv(DATA_OUT / "inference_latency_vram.csv", rows)
    print("  -> Saved inference_latency_vram.{json,csv}", flush=True)
    return payload


# =============================================================================
# PART 2: 3-SEED FULL MECHANISM & STAGE-1 DIAGNOSTICS (R2-C3)
# =============================================================================
def _slice_eval(pred: np.ndarray, targets: np.ndarray, drift_mask: np.ndarray, city: str) -> Dict[str, Any]:
    if pred.ndim == 4 and pred.shape[-1] == 1:
        pred = pred[..., 0]
    out: Dict[str, Any] = {
        "overall": masked_metrics_f64(pred, targets),
        "h12": masked_metrics_f64(pred[:, 11, :], targets[:, 11, :]),
        "stable": masked_metrics_f64(pred[:, :, ~drift_mask], targets[:, :, ~drift_mask]),
        "drift": masked_metrics_f64(pred[:, :, drift_mask], targets[:, :, drift_mask]),
    }
    n_te = targets.shape[0]
    num_nodes = targets.shape[2]
    y_m = targets != 0.0
    cnt = y_m.sum(axis=(0, 1)).astype(np.float64)
    abs_err = np.where(y_m, np.abs(pred.astype(np.float64) - targets.astype(np.float64)), 0.0)
    sensor_mae = np.divide(abs_err.sum(axis=(0, 1)), cnt, out=np.zeros(num_nodes), where=cnt > 0)
    sensor_rmse = np.sqrt(np.divide((abs_err * abs_err).sum(axis=(0, 1)), cnt, out=np.zeros(num_nodes), where=cnt > 0))
    k10 = max(1, int(round(num_nodes * 0.10)))
    hard_idx = np.argsort(sensor_mae)[-k10:]
    out["top10pct_hard_MAE"] = round(float(sensor_mae[hard_idx].mean()), 4)
    out["_sensor_mae"] = sensor_mae

    n_days = math.ceil(n_te / 288)
    per_day = []
    for d in range(n_days):
        s, e = d * 288, min(n_te, (d + 1) * 288)
        per_day.append(masked_metrics_f64(pred[s:e], targets[s:e])["MAE"])
    out["_per_day_mae"] = np.asarray(per_day, dtype=np.float64)

    if city == "PEMS03":
        idx_tg = slice(9 * 288, 11 * 288)
        norm_mask = np.zeros(n_te, dtype=bool)
        norm_mask[0 : 8 * 288] = True
        norm_mask[12 * 288 : min(n_te, 18 * 288)] = True
        out["thanksgiving_day9_10"] = masked_metrics_f64(pred[idx_tg], targets[idx_tg])
        out["normal_14d"] = masked_metrics_f64(pred[norm_mask], targets[norm_mask])
        out["sensor_160_MAE"] = round(float(sensor_mae[160]), 4)
        out["sensor_160_RMSE"] = round(float(sensor_rmse[160]), 4)
    elif city == "PEMS04":
        idx_d2 = slice(2 * 288, 3 * 288)
        idx_d9 = slice(9 * 288, 10 * 288)
        steady_mask = np.ones(n_te, dtype=bool)
        steady_mask[idx_d2] = False
        steady_mask[idx_d9] = False
        out["presidents_day_day2"] = masked_metrics_f64(pred[idx_d2], targets[idx_d2])
        out["echo_day9"] = masked_metrics_f64(pred[idx_d9], targets[idx_d9])
        out["steady_10d"] = masked_metrics_f64(pred[steady_mask], targets[steady_mask])
    return out


def _find_task_dir(exp_id: str, task_key: str) -> Path:
    for sub in (
        Path("raw_logs") / "remote_final" / "cloud-gpu" / "full_runs" / task_key,
        Path("raw_logs") / "full_runs" / task_key,
    ):
        cand = PAPER_ROOT / "experiments" / exp_id / sub
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Missing task dir for {exp_id}/{task_key}")


def _find_pred_and_ckpt(task_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    preds = sorted(task_dir.glob("*/test_results/prediction.npy"))
    ckpts = sorted(task_dir.glob("*/*_best_val_MAE.pt"))
    return (preds[-1] if preds else None, ckpts[-1] if ckpts else None)


def _compute_stage1_and_gate_diagnostics(manifest: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
    """Streaming, memory-safe Stage-1 rank/cosine/prior-MAE + 3-seed real-test gate activation stats."""
    out: Dict[str, Any] = {}
    for city in ["PEMS08", "PEMS04", "PEMS03", "PEMS07"]:
        print(f"  [stage1+gate] {city}...", flush=True)
        ds_dir = str((DATASETS_ROOT / city).resolve())
        num_nodes = int(FSGPT_DATASET_PRESETS[city]["num_nodes"])
        s1_ckpt = resolve_artifact_path(manifest["checkpoints"]["stage1_v1_main_3L"][city]["path"])

        tr_ds = DoPForecastDataset(dataset_name=city, mode="train", data_file_path=ds_dir)
        te_ds = DoPForecastDataset(dataset_name=city, mode="test", data_file_path=ds_dir)
        scaler = DoPGlobalZScoreScaler()
        scaler.fit(tr_ds.data)

        # Compute drift mask identically before releasing tr_ds
        _, drift_mask, _ = load_city_targets_and_drift(city)
        drift_t = torch.from_numpy(drift_mask).to(dev)
        stable_t = ~drift_t

        cfg_s1 = FSGPTPretrainConfig(
            dataset_name=city, dataset_dir=ds_dir, used_length=2016,
            num_spa_layers=3, use_bf16=(dev.type == "cuda"),
        )
        m_s1 = FSGPTPretrainForForecasting(cfg_s1).to(dev)
        load_fsgpt_stage1_state_dict(m_s1.core, str(s1_ckpt), allow_cross_city=False)
        m_s1.eval()

        # Load only the tiny 2,048-param ConflictAwareFusionGate per seed (instead of full GWNet!)
        gates: Dict[int, Any] = {}
        for seed in [42, 43, 44]:
            ckpt_p = resolve_artifact_path(manifest["checkpoints"]["stage2_v1_main_3L"][f"{city}_s{seed}"]["path"])
            m_s2 = build_stage2_model_from_ckpt(city, ckpt_p, use_conflict_gate=True, dev=dev)
            gates[seed] = m_s2.core.conflict_gate
            # Detach backend to free VRAM immediately
            del m_s2.core.backend
            del m_s2
        torch.cuda.empty_cache()

        # Stream test split in small chunks (bs <= 8) — ZERO giant full-test tensor hoarding!
        bs = 4 if num_nodes > 500 else 8
        ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=0)
        n_te = len(te_ds)
        n_days = math.ceil(n_te / 288)

        h_eval_list, h_train_list = [], []
        # Streaming accumulators for standalone y_prior metrics
        prior_abs_sum = 0.0
        prior_sq_sum = 0.0
        prior_ape_sum = 0.0
        prior_cnt = 0
        day_abs = np.zeros(n_days, dtype=np.float64)
        day_cnt = np.zeros(n_days, dtype=np.float64)
        nm_abs = 0.0
        nm_sq = 0.0
        nm_ape = 0.0
        nm_cnt = 0

        d_per_city_all = np.empty((n_te,), dtype=np.float32)
        d_his_city_all = np.empty((n_te,), dtype=np.float32)

        seed_acc: Dict[int, Dict[str, float]] = {
            s: {
                "gp_sum": 0.0, "gh_sum": 0.0, "lt095_sum": 0.0, "n_win": 0.0,
                "gp_stable_sum": 0.0, "gp_drift_sum": 0.0,
                "gp_tg_sum": 0.0, "gh_tg_sum": 0.0, "n_tg": 0.0,
                "gp_nm_sum": 0.0, "n_nm": 0.0,
                "gp_d2_sum": 0.0, "n_d2": 0.0, "gp_d9_sum": 0.0, "n_d9": 0.0,
                "gp_st10_sum": 0.0, "n_st10": 0.0,
            }
            for s in (42, 43, 44)
        }

        idx = 0
        rank_stride = max(1, (n_te // bs) // 50)
        ref_gate = gates[42]

        with torch.inference_mode():
            for b_i, batch in enumerate(ld):
                b_sz = batch["inputs"].shape[0]
                long_in = scaler.transform(batch["long_inputs"].to(dev))
                long_ts = batch["long_inputs_timestamps"].to(dev)
                short_in = scaler.transform(batch["inputs"].to(dev))
                per_in = long_in[:, :12, :]
                vb = batch["long_inputs_valid"].to(dev).bool()

                h_ev, yp_ev = m_s1.encode_last_patch_with_prior(long_in, long_ts)

                # Stream prior metrics on CPU float64
                yp_raw = scaler.inverse_transform(yp_ev).cpu().numpy().astype(np.float64)
                tgt_b = batch["targets"].numpy().astype(np.float64)
                if tgt_b.ndim == 4:
                    tgt_b = tgt_b[..., 0]
                m_nz = tgt_b != 0.0
                diff = np.where(m_nz, np.abs(yp_raw - tgt_b), 0.0)
                prior_abs_sum += float(diff.sum())
                prior_sq_sum += float((diff * diff).sum())
                prior_ape_sum += float(np.where(m_nz, diff / np.maximum(np.abs(tgt_b), 1e-12), 0.0).sum())
                prior_cnt += int(m_nz.sum())

                for j in range(b_sz):
                    g_idx = idx + j
                    d_idx = g_idx // 288
                    mj = m_nz[j]
                    dj = diff[j]
                    c_j = int(mj.sum())
                    day_abs[d_idx] += float(dj.sum())
                    day_cnt[d_idx] += c_j
                    if city == "PEMS03" and (g_idx < 8 * 288 or (12 * 288 <= g_idx < 18 * 288)):
                        nm_abs += float(dj.sum())
                        nm_sq += float((dj * dj).sum())
                        nm_ape += float(np.where(mj, dj / np.maximum(np.abs(tgt_b[j]), 1e-12), 0.0).sum())
                        nm_cnt += c_j

                # Boundary conflicts
                _, dpc = ref_gate._boundary_discrepancy(short_in, per_in, vb)
                _, dhc = ref_gate._boundary_discrepancy(short_in, yp_ev, vb)
                d_per_city_all[idx : idx + b_sz] = dpc[:, 0, 0, 0].cpu().numpy()
                d_his_city_all[idx : idx + b_sz] = dhc[:, 0, 0, 0].cpu().numpy()

                # Stream 3-seed gate stats on GPU (chunk size <= 8 -> tiny VRAM!)
                win_ids = np.arange(idx, idx + b_sz)
                for seed, gate in gates.items():
                    gh, gp = gate.compute_gates(short_in, per_in, yp_ev, vb)
                    acc = seed_acc[seed]
                    gp_bn = gp.mean(dim=1).squeeze(-1)  # [B, N]
                    gh_bn = gh.mean(dim=1).squeeze(-1)  # [B, N]
                    acc["gp_sum"] += float(gp_bn.mean(dim=1).sum().item())
                    acc["gh_sum"] += float(gh_bn.mean(dim=1).sum().item())
                    acc["lt095_sum"] += float((gp < 0.95).float().mean(dim=(1, 2, 3)).sum().item())
                    acc["gp_stable_sum"] += float(gp_bn[:, stable_t].mean(dim=1).sum().item())
                    acc["gp_drift_sum"] += float(gp_bn[:, drift_t].mean(dim=1).sum().item())
                    acc["n_win"] += float(b_sz)
                    if city == "PEMS03":
                        tg_sel = (win_ids >= 9 * 288) & (win_ids < 11 * 288)
                        nm_sel = (win_ids < 8 * 288) | ((win_ids >= 12 * 288) & (win_ids < 18 * 288))
                        if tg_sel.any():
                            t_m = torch.from_numpy(tg_sel).to(dev)
                            acc["gp_tg_sum"] += float(gp_bn[t_m].mean(dim=1).sum().item())
                            acc["gh_tg_sum"] += float(gh_bn[t_m].mean(dim=1).sum().item())
                            acc["n_tg"] += float(tg_sel.sum())
                        if nm_sel.any():
                            n_m = torch.from_numpy(nm_sel).to(dev)
                            acc["gp_nm_sum"] += float(gp_bn[n_m].mean(dim=1).sum().item())
                            acc["n_nm"] += float(nm_sel.sum())
                    elif city == "PEMS04":
                        d2_sel = (win_ids >= 2 * 288) & (win_ids < 3 * 288)
                        d9_sel = (win_ids >= 9 * 288) & (win_ids < 10 * 288)
                        st_sel = (~d2_sel) & (~d9_sel)
                        if d2_sel.any():
                            acc["gp_d2_sum"] += float(gp_bn[torch.from_numpy(d2_sel).to(dev)].mean(dim=1).sum().item())
                            acc["n_d2"] += float(d2_sel.sum())
                        if d9_sel.any():
                            acc["gp_d9_sum"] += float(gp_bn[torch.from_numpy(d9_sel).to(dev)].mean(dim=1).sum().item())
                            acc["n_d9"] += float(d9_sel.sum())
                        if st_sel.any():
                            acc["gp_st10_sum"] += float(gp_bn[torch.from_numpy(st_sel).to(dev)].mean(dim=1).sum().item())
                            acc["n_st10"] += float(st_sel.sum())
                    del gh, gp, gp_bn, gh_bn

                if b_i % rank_stride == 0 and len(h_eval_list) < 50:
                    h_eval_list.append(h_ev.cpu())
                    m_s1.train()
                    h_tr, _ = m_s1.encode_last_patch_with_prior(long_in, long_ts)
                    m_s1.eval()
                    h_train_list.append(h_tr.cpu())
                idx += b_sz

        h_ev_cat = torch.cat(h_eval_list, dim=0)
        h_tr_cat = torch.cat(h_train_list, dim=0)
        rank_stats = compute_representation_rank_stats(h_ev_cat.reshape(-1, h_ev_cat.shape[-1]))
        cos_tr_ev = float(F.cosine_similarity(h_tr_cat.reshape(-1, 96), h_ev_cat.reshape(-1, 96), dim=-1).mean().item())

        prior_overall = {
            "MAE": round(prior_abs_sum / prior_cnt, 6),
            "RMSE": round(math.sqrt(prior_sq_sum / prior_cnt), 6),
            "MAPE_pct": round(prior_ape_sum / prior_cnt * 100.0, 4),
        }
        day_prior_maes = [float(day_abs[d] / max(day_cnt[d], 1.0)) for d in range(n_days)]
        prior_normal = None
        if city == "PEMS03" and nm_cnt > 0:
            prior_normal = {
                "MAE": round(nm_abs / nm_cnt, 6),
                "RMSE": round(math.sqrt(nm_sq / nm_cnt), 6),
                "MAPE_pct": round(nm_ape / nm_cnt * 100.0, 4),
            }

        seed_gate_runs = []
        for seed in (42, 43, 44):
            acc = seed_acc[seed]
            nw = max(acc["n_win"], 1.0)
            rec = {
                "seed": seed,
                "g_per_mean_all": round(acc["gp_sum"] / nw, 5),
                "g_his_mean_all": round(acc["gh_sum"] / nw, 5),
                "g_per_lt095_pct": round(acc["lt095_sum"] / nw * 100.0, 4),
                "g_per_stable_mean": round(acc["gp_stable_sum"] / nw, 5),
                "g_per_drift_mean": round(acc["gp_drift_sum"] / nw, 5),
                "eff_params": gates[seed].get_effective_params(),
            }
            if city == "PEMS03":
                rec["g_per_thanksgiving"] = round(acc["gp_tg_sum"] / max(acc["n_tg"], 1.0), 5)
                rec["g_per_normal14d"] = round(acc["gp_nm_sum"] / max(acc["n_nm"], 1.0), 5)
                rec["g_his_thanksgiving"] = round(acc["gh_tg_sum"] / max(acc["n_tg"], 1.0), 5)
            elif city == "PEMS04":
                rec["g_per_day2"] = round(acc["gp_d2_sum"] / max(acc["n_d2"], 1.0), 5)
                rec["g_per_day9"] = round(acc["gp_d9_sum"] / max(acc["n_d9"], 1.0), 5)
                rec["g_per_steady10d"] = round(acc["gp_st10_sum"] / max(acc["n_st10"], 1.0), 5)
            seed_gate_runs.append(rec)

        d_summary: Dict[str, Any] = {
            "d_per_city_mean": round(float(d_per_city_all.mean()), 4),
            "d_his_city_mean": round(float(d_his_city_all.mean()), 4),
        }
        if city == "PEMS03":
            idx_tg = slice(9 * 288, 11 * 288)
            nm = np.zeros(n_te, dtype=bool)
            nm[0 : 8 * 288] = True
            nm[12 * 288 : min(n_te, 18 * 288)] = True
            d_tg = float(d_per_city_all[idx_tg].mean())
            d_nm = float(d_per_city_all[nm].mean())
            d_summary["d_per_city_thanksgiving"] = round(d_tg, 4)
            d_summary["d_per_city_normal14d"] = round(d_nm, 4)
            d_summary["d_per_city_tg_ratio"] = round(d_tg / max(d_nm, 1e-8), 3)
            d_summary["d_his_city_thanksgiving"] = round(float(d_his_city_all[idx_tg].mean()), 4)
        elif city == "PEMS04":
            idx_d2 = slice(2 * 288, 3 * 288)
            idx_d9 = slice(9 * 288, 10 * 288)
            sm = np.ones(n_te, dtype=bool)
            sm[idx_d2] = False
            sm[idx_d9] = False
            d_st = float(d_per_city_all[sm].mean())
            d_summary["d_per_city_day2"] = round(float(d_per_city_all[idx_d2].mean()), 4)
            d_summary["d_per_city_day9"] = round(float(d_per_city_all[idx_d9].mean()), 4)
            d_summary["d_per_city_steady10d"] = round(d_st, 4)

        gate_3seed_summary = {
            "g_per_mean_all": summarize_seeds([r["g_per_mean_all"] for r in seed_gate_runs], 4),
            "g_his_mean_all": summarize_seeds([r["g_his_mean_all"] for r in seed_gate_runs], 4),
            "g_per_lt095_pct": summarize_seeds([r["g_per_lt095_pct"] for r in seed_gate_runs], 3),
            "g_per_stable_mean": summarize_seeds([r["g_per_stable_mean"] for r in seed_gate_runs], 4),
            "g_per_drift_mean": summarize_seeds([r["g_per_drift_mean"] for r in seed_gate_runs], 4),
        }
        if city == "PEMS03":
            gate_3seed_summary["g_per_thanksgiving"] = summarize_seeds([r["g_per_thanksgiving"] for r in seed_gate_runs], 4)
            gate_3seed_summary["g_per_normal14d"] = summarize_seeds([r["g_per_normal14d"] for r in seed_gate_runs], 4)
        elif city == "PEMS04":
            gate_3seed_summary["g_per_day2"] = summarize_seeds([r["g_per_day2"] for r in seed_gate_runs], 4)
            gate_3seed_summary["g_per_day9"] = summarize_seeds([r["g_per_day9"] for r in seed_gate_runs], 4)

        out[city] = {
            "num_nodes": num_nodes,
            "stage1_rank": {
                "effective_rank": round(float(rank_stats["effective_rank"]), 3),
                "pc1_ratio_pct": round(float(rank_stats["pc1_var_pct"]), 2),
                "cos_train_eval": round(cos_tr_ev, 4),
            },
            "stage1_prior_overall": prior_overall,
            "stage1_prior_normal14d": prior_normal,
            "stage1_prior_day_mae_stats": {
                "n_days": n_days,
                "median": round(float(np.median(day_prior_maes)), 3),
                "iqr_p25_p75": [round(float(np.percentile(day_prior_maes, 25)), 3), round(float(np.percentile(day_prior_maes, 75)), 3)],
                "mean_std_across_days": f"{np.mean(day_prior_maes):.3f} ± {np.std(day_prior_maes, ddof=1):.3f}",
            },
            "boundary_conflict": d_summary,
            "gate_3seed_runs": seed_gate_runs,
            "gate_3seed_summary": gate_3seed_summary,
        }
        del m_s1, gates, tr_ds, te_ds, h_eval_list, h_train_list, h_ev_cat, h_tr_cat
        gc.collect()
        torch.cuda.empty_cache()
    return out


def run_part_diagnostics(dev: torch.device, city_diags_only: bool = False) -> Dict[str, Any]:
    print("\n=== [PART 2] 3-Seed Mechanism & Stage-1 Diagnostics (R2-C3) ===", flush=True)
    manifest = load_manifest()
    # Map reference runs from manifest.table2_ablations
    ab_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for entry in manifest["paper_tables"]["table2_ablations"]["runs"]:
        ab_map[(entry["dataset"], entry["role"])] = (entry["exp_id"], entry["task_key"])

    city_diags: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    for city in ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]:
        print(f"  [3-seed slices] {city}...", flush=True)
        targets, drift_mask, prof = load_city_targets_and_drift(city)

        # Load comparison baselines
        refs: Dict[str, Any] = {}
        for role in ["NoPretrain_bs8", "NoPretrain_bs32", "wo_K8_and_L2Gate", "wo_L2Gate_Layer1_only", "wo_MismatchAug_3L", "scalar_gate_shared_v2"]:
            if (city, role) not in ab_map:
                continue
            exp_id, tk = ab_map[(city, role)]
            pred_p, ckpt_p = _find_pred_and_ckpt(_find_task_dir(exp_id, tk))
            if pred_p is None:
                continue
            pred = np.load(pred_p, mmap_mode="r")
            ev = _slice_eval(pred, targets, drift_mask, city)
            if ckpt_p is not None:
                ev["weight_norms"] = extract_weight_norms(ckpt_p)
            refs[role] = ev

        # Load cross-city if available
        if city in ("PEMS03", "PEMS04", "PEMS08"):
            cc_ckpt = resolve_artifact_path(manifest["checkpoints"]["stage2_v1_cross_city_p07"][f"PEMS07_to_{city}"]["path"])
            cc_pred = cc_ckpt.parent / "test_results" / "prediction.npy"
            ev_cc = _slice_eval(np.load(cc_pred, mmap_mode="r"), targets, drift_mask, city)
            ev_cc["weight_norms"] = extract_weight_norms(cc_ckpt)
            refs["cross_city_P07"] = ev_cc

        # Load all 3 seeds of FSG-PT 3L Full
        seed_runs: List[Dict[str, Any]] = []
        for seed in [42, 43, 44]:
            ckpt_p = resolve_artifact_path(manifest["checkpoints"]["stage2_v1_main_3L"][f"{city}_s{seed}"]["path"])
            pred_p = ckpt_p.parent / "test_results" / "prediction.npy"
            ev = _slice_eval(np.load(pred_p, mmap_mode="r"), targets, drift_mask, city)
            ev["seed"] = seed
            ev["weight_norms"] = extract_weight_norms(ckpt_p)
            # Pairwise win rates vs 1-rep & K=8 no-gate & NoPretrain_bs8
            for cmp_role in ["wo_K8_and_L2Gate", "wo_L2Gate_Layer1_only", "NoPretrain_bs8"]:
                if cmp_role in refs:
                    win_sensors = int((ev["_sensor_mae"] < refs[cmp_role]["_sensor_mae"]).sum())
                    win_days = int((ev["_per_day_mae"] < refs[cmp_role]["_per_day_mae"]).sum())
                    ev[f"win_sensors_vs_{cmp_role}_pct"] = round(win_sensors / prof["num_nodes"] * 100.0, 2)
                    ev[f"win_days_vs_{cmp_role}"] = f"{win_days}/{prof['n_days']}"
            seed_runs.append(ev)

        # Strip numpy scratch arrays before JSON serialization
        def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        nogate_skip = refs["wo_L2Gate_Layer1_only"]["weight_norms"]["skip_convs_l2"]
        nopre8_drift = refs["NoPretrain_bs8"]["drift"]["MAE"] if "NoPretrain_bs8" in refs else float("nan")
        nopre32_drift = refs["NoPretrain_bs32"]["drift"]["MAE"] if "NoPretrain_bs32" in refs else float("nan")

        agg: Dict[str, Any] = {
            "overall_MAE": summarize_seeds([r["overall"]["MAE"] for r in seed_runs], 4),
            "overall_RMSE": summarize_seeds([r["overall"]["RMSE"] for r in seed_runs], 4),
            "overall_MAPE_pct": summarize_seeds([r["overall"]["MAPE_pct"] for r in seed_runs], 2),
            "h12_MAE": summarize_seeds([r["h12"]["MAE"] for r in seed_runs], 4),
            "stable_MAE": summarize_seeds([r["stable"]["MAE"] for r in seed_runs], 4),
            "drift_MAE": summarize_seeds([r["drift"]["MAE"] for r in seed_runs], 4),
            "delta_drift_vs_NoPretrain_bs8": summarize_seeds([r["drift"]["MAE"] - nopre8_drift for r in seed_runs], 4),
            "delta_drift_vs_NoPretrain_bs32": summarize_seeds([r["drift"]["MAE"] - nopre32_drift for r in seed_runs], 4),
            "top10pct_hard_MAE": summarize_seeds([r["top10pct_hard_MAE"] for r in seed_runs], 4),
            "skip_convs_l2": summarize_seeds([r["weight_norms"]["skip_convs_l2"] for r in seed_runs], 2),
            "skip_convs_pct_vs_nogate": summarize_seeds(
                [(r["weight_norms"]["skip_convs_l2"] / nogate_skip - 1.0) * 100.0 for r in seed_runs], 2
            ),
            "fc_his_l2": summarize_seeds([r["weight_norms"]["fc_his_l2"] for r in seed_runs], 2),
            "fc_per_l2": summarize_seeds([r["weight_norms"]["fc_per_l2"] for r in seed_runs], 2),
            "win_sensors_vs_1rep_pct": summarize_seeds([r["win_sensors_vs_wo_K8_and_L2Gate_pct"] for r in seed_runs], 2),
        }

        if city == "PEMS03":
            tg_nogate = refs["wo_L2Gate_Layer1_only"]["thanksgiving_day9_10"]["MAE"]
            tg_1rep = refs["wo_K8_and_L2Gate"]["thanksgiving_day9_10"]["MAE"]
            tg_noaug = refs["wo_MismatchAug_3L"]["thanksgiving_day9_10"]["MAE"]
            agg["thanksgiving_MAE"] = summarize_seeds([r["thanksgiving_day9_10"]["MAE"] for r in seed_runs], 4)
            agg["thanksgiving_delta_vs_nogate"] = summarize_seeds([r["thanksgiving_day9_10"]["MAE"] - tg_nogate for r in seed_runs], 4)
            agg["thanksgiving_delta_vs_1rep"] = summarize_seeds([r["thanksgiving_day9_10"]["MAE"] - tg_1rep for r in seed_runs], 4)
            agg["thanksgiving_ref_nogate"] = round(tg_nogate, 4)
            agg["thanksgiving_ref_1rep"] = round(tg_1rep, 4)
            agg["thanksgiving_ref_noaug"] = round(tg_noaug, 4)
            agg["normal_14d_MAE"] = summarize_seeds([r["normal_14d"]["MAE"] for r in seed_runs], 4)
            agg["sensor_160_RMSE"] = summarize_seeds([r["sensor_160_RMSE"] for r in seed_runs], 2)
            agg["sensor_160_RMSE_ref_nogate"] = refs["wo_L2Gate_Layer1_only"]["sensor_160_RMSE"]
        elif city == "PEMS04":
            d2_nogate = refs["wo_L2Gate_Layer1_only"]["presidents_day_day2"]["MAE"]
            agg["presidents_day2_MAE"] = summarize_seeds([r["presidents_day_day2"]["MAE"] for r in seed_runs], 4)
            agg["presidents_day2_delta_vs_nogate"] = summarize_seeds([r["presidents_day_day2"]["MAE"] - d2_nogate for r in seed_runs], 4)
            agg["presidents_day2_ref_nogate"] = round(d2_nogate, 4)
            agg["echo_day9_MAE"] = summarize_seeds([r["echo_day9"]["MAE"] for r in seed_runs], 4)
            agg["steady_10d_MAE"] = summarize_seeds([r["steady_10d"]["MAE"] for r in seed_runs], 4)

        city_diags[city] = {
            "profile": prof,
            "full_3L_3seed_summary": agg,
            "full_3L_per_seed": [_clean(r) for r in seed_runs],
            "reference_baselines": {k: _clean(v) for k, v in refs.items()},
        }

        summary_rows.append({
            "dataset": city,
            "n_nodes": prof["num_nodes"],
            "n_drift": prof["n_drift"],
            "MAE_3seed": agg["overall_MAE"]["fmt"],
            "RMSE_3seed": agg["overall_RMSE"]["fmt"],
            "stable_MAE_3seed": agg["stable_MAE"]["fmt"],
            "drift_MAE_3seed": agg["drift_MAE"]["fmt"],
            "dDrift_vs_NoPre8": agg["delta_drift_vs_NoPretrain_bs8"]["fmt"],
            "skip_L2_3seed": agg["skip_convs_l2"]["fmt"],
            "skip_pct_vs_NoGate": agg["skip_convs_pct_vs_nogate"]["fmt"],
            "win_vs_1rep_pct": agg["win_sensors_vs_1rep_pct"]["fmt"],
            "special_slice": (
                f"TG={agg['thanksgiving_MAE']['fmt']} (vs NoGate {agg['thanksgiving_delta_vs_nogate']['fmt']}, vs 1-rep {agg['thanksgiving_delta_vs_1rep']['fmt']})"
                if city == "PEMS03"
                else (
                    f"PresDay={agg['presidents_day2_MAE']['fmt']} (vs NoGate {agg['presidents_day2_delta_vs_nogate']['fmt']})"
                    if city == "PEMS04"
                    else f"Hard10%={agg['top10pct_hard_MAE']['fmt']}"
                )
            ),
        })
        del targets
        gc.collect()

    if city_diags_only:
        payload = {"cities_3seed_slices": city_diags}
        write_json(DATA_OUT / "multiseed_slices_diagnostics.json", payload)
        write_csv(DATA_OUT / "multiseed_mechanism_diagnostics.csv", summary_rows)
        print("  -> Saved multiseed_slices_diagnostics.json + multiseed_mechanism_diagnostics.csv", flush=True)
        return payload

    s1_gate = _compute_stage1_and_gate_diagnostics(manifest, dev)
    payload = {
        "cities_3seed_slices": city_diags,
        "stage1_and_gate_3seed": s1_gate,
    }
    write_json(DATA_OUT / "multiseed_mechanism_diagnostics.json", payload)
    write_csv(DATA_OUT / "multiseed_mechanism_diagnostics.csv", summary_rows)
    print("  -> Saved multiseed_mechanism_diagnostics.{json,csv}", flush=True)
    return payload


def run_part_stage1_gate(dev: torch.device) -> Dict[str, Any]:
    print("\n=== [PART 2B] Stage-1 Health & 3-Seed Real-Test Gate Trajectories (R2-C3/C4) ===", flush=True)
    manifest = load_manifest()
    s1_gate = _compute_stage1_and_gate_diagnostics(manifest, dev)
    write_json(DATA_OUT / "stage1_and_gate_3seed.json", s1_gate)
    rows = []
    for city, info in s1_gate.items():
        gs = info["gate_3seed_summary"]
        bc = info["boundary_conflict"]
        rows.append({
            "dataset": city,
            "num_nodes": info["num_nodes"],
            "eff_rank": info["stage1_rank"]["effective_rank"],
            "pc1_pct": info["stage1_rank"]["pc1_ratio_pct"],
            "cos_tr_ev": info["stage1_rank"]["cos_train_eval"],
            "prior_MAE": info["stage1_prior_overall"]["MAE"],
            "prior_normal14d_MAE": info["stage1_prior_normal14d"]["MAE"] if info["stage1_prior_normal14d"] else "",
            "prior_day_IQR": str(info["stage1_prior_day_mae_stats"]["iqr_p25_p75"]),
            "d_per_city": bc["d_per_city_mean"],
            "d_his_city": bc["d_his_city_mean"],
            "g_per_all_3s": gs["g_per_mean_all"]["fmt"],
            "g_his_all_3s": gs["g_his_mean_all"]["fmt"],
            "g_per_lt095_pct_3s": gs["g_per_lt095_pct"]["fmt"],
            "g_per_stable_3s": gs["g_per_stable_mean"]["fmt"],
            "g_per_drift_3s": gs["g_per_drift_mean"]["fmt"],
        })
    write_csv(DATA_OUT / "stage1_and_gate_3seed.csv", rows)
    print("  -> Saved stage1_and_gate_3seed.{json,csv}", flush=True)
    return s1_gate


# =============================================================================
# PART 3: INDEPENDENT UNSEEN NON-SWAP SHOCKS ON STEADY PEMS08 (R2-C4)
# =============================================================================
def run_part_shocks(dev: torch.device) -> Dict[str, Any]:
    """Evaluate frozen PEMS08 (2016 steady, zero real holidays) 3-seed models on
    unseen physical shocks NEVER present in circular-swap training augmentation:
      - Shock A1/A2: Sudden city-wide holiday amplitude drop (-50%, -70%) on current day
                     (real Stage-1 re-encodes the shocked last 1h patch while 7d X_per stays unshocked)
      - Shock B1/B2: Localized sensor step drift (+1.5 sigma / -1.5 sigma) on 10% unseen sensors (3 draws)
    """
    print("\n=== [PART 3] Independent Unseen Non-Swap Shock Eval on Steady PEMS08 (R2-C4) ===", flush=True)
    manifest = load_manifest()
    city = "PEMS08"
    ds_dir = str((DATASETS_ROOT / city).resolve())
    num_nodes = 170

    tr_ds = DoPForecastDataset(dataset_name=city, mode="train", data_file_path=ds_dir)
    te_ds = DoPForecastDataset(dataset_name=city, mode="test", data_file_path=ds_dir)
    scaler = DoPGlobalZScoreScaler()
    scaler.fit(tr_ds.data)
    mean_v = float(scaler.stats["mean"])
    std_v = float(scaler.stats["std"])

    # Load frozen Stage-1 PEMS08
    s1_ckpt = resolve_artifact_path(manifest["checkpoints"]["stage1_v1_main_3L"][city]["path"])
    cfg_s1 = FSGPTPretrainConfig(
        dataset_name=city, dataset_dir=ds_dir, used_length=2016,
        num_spa_layers=3, use_bf16=(dev.type == "cuda"),
    )
    m_s1 = FSGPTPretrainForForecasting(cfg_s1).to(dev)
    load_fsgpt_stage1_state_dict(m_s1.core, str(s1_ckpt), allow_cross_city=False)
    m_s1.eval()

    # Load Stage-2 models: 3 seeds of Full 3L + K=8 NoGate + w/o Aug 3L
    ab_map = {(e["dataset"], e["role"]): (e["exp_id"], e["task_key"]) for e in manifest["paper_tables"]["table2_ablations"]["runs"]}
    _, nogate_ckpt = _find_pred_and_ckpt(_find_task_dir(*ab_map[(city, "wo_L2Gate_Layer1_only")]))
    _, noaug_ckpt = _find_pred_and_ckpt(_find_task_dir(*ab_map[(city, "wo_MismatchAug_3L")]))
    s2_models: Dict[str, FSGPTCachedForecastForForecasting] = {
        "K8_NoGate": build_stage2_model_from_ckpt(city, nogate_ckpt, use_conflict_gate=False, dev=dev),
        "wo_Aug_3L": build_stage2_model_from_ckpt(city, noaug_ckpt, use_conflict_gate=True, dev=dev),
    }
    for seed in [42, 43, 44]:
        ckpt_p = resolve_artifact_path(manifest["checkpoints"]["stage2_v1_main_3L"][f"{city}_s{seed}"]["path"])
        s2_models[f"FSGPT_3L_s{seed}"] = build_stage2_model_from_ckpt(city, ckpt_p, use_conflict_gate=True, dev=dev)

    # Evaluate on evenly spaced 720-window subset (2.5 full days across test split) for fast exact S1+S2 shock eval
    eval_indices = list(range(0, len(te_ds), 5))  # 714 windows spanning all 13 test days

    def _eval_episode(ep_name: str, transform_fn) -> Dict[str, Any]:
        preds = {k: [] for k in s2_models}
        tgts_list = []
        g_per_stats = {k: [] for k in s2_models if k != "K8_NoGate"}
        d_city_list = []
        node_mask_used = None

        bs = 16
        with torch.inference_mode():
            for s in range(0, len(eval_indices), bs):
                idxs = eval_indices[s : s + bs]
                samples = [te_ds[i] for i in idxs]
                inp_raw = torch.stack([torch.as_tensor(x["inputs"], dtype=torch.float32) for x in samples], dim=0)
                inp_ts = torch.stack([torch.as_tensor(x["inputs_timestamps"], dtype=torch.float32) for x in samples], dim=0).to(dev)
                long_raw = torch.stack([torch.as_tensor(x["long_inputs"], dtype=torch.float32) for x in samples], dim=0)
                long_ts = torch.stack([torch.as_tensor(x["long_inputs_timestamps"], dtype=torch.float32) for x in samples], dim=0).to(dev)
                tgt_raw = torch.stack([torch.as_tensor(x["targets"], dtype=torch.float32) for x in samples], dim=0)
                if tgt_raw.ndim == 4:
                    tgt_raw = tgt_raw[..., 0]
                valid = torch.tensor([bool(x["long_inputs_valid"]) for x in samples], dtype=torch.bool, device=dev)

                inp_s, long_s, tgt_s, nmask = transform_fn(inp_raw, long_raw, tgt_raw)
                node_mask_used = nmask

                inp_norm = scaler.transform(inp_s.to(dev))
                long_norm = scaler.transform(long_s.to(dev))
                per_norm = long_norm[:, :12, :]  # 7 days prior stays unshocked!

                h_ev, yp_ev = m_s1.encode_last_patch_with_prior(long_norm, long_ts)
                # Compute boundary conflict using s42 gate helper
                _, dpc = s2_models["FSGPT_3L_s42"].core.conflict_gate._boundary_discrepancy(inp_norm, per_norm, valid)
                d_city_list.append(dpc[:, 0, 0, 0].cpu().numpy())

                for mname, m in s2_models.items():
                    if m.core.conflict_gate is not None:
                        _, gp = m.core.conflict_gate.compute_gates(inp_norm, per_norm, yp_ev, valid)
                        g_per_stats[mname].append(gp.mean(dim=1).squeeze(-1).cpu().numpy())
                    pred_norm = m(inp_norm, inp_ts, h_ev, per_norm, yp_ev, valid)
                    pred_raw = scaler.inverse_transform(pred_norm).cpu().numpy()
                    if pred_raw.ndim == 4:
                        pred_raw = pred_raw[..., 0]
                    preds[mname].append(pred_raw)
                tgts_list.append(tgt_s.numpy())

        tgts_all = np.concatenate(tgts_list, axis=0)
        d_city_arr = np.concatenate(d_city_list, axis=0)

        res: Dict[str, Any] = {
            "episode": ep_name,
            "num_windows": int(tgts_all.shape[0]),
            "d_per_city_mean": round(float(d_city_arr.mean()), 4),
            "models": {},
        }
        for mname in s2_models:
            p_all = np.concatenate(preds[mname], axis=0)
            mrec: Dict[str, Any] = {"overall": masked_metrics_f64(p_all, tgts_all)}
            if node_mask_used is not None:
                mrec["shocked_nodes"] = masked_metrics_f64(p_all[:, :, node_mask_used], tgts_all[:, :, node_mask_used])
                mrec["normal_nodes"] = masked_metrics_f64(p_all[:, :, ~node_mask_used], tgts_all[:, :, ~node_mask_used])
            if mname in g_per_stats:
                gp_all = np.concatenate(g_per_stats[mname], axis=0)
                mrec["g_per_mean"] = round(float(gp_all.mean()), 4)
                if node_mask_used is not None:
                    mrec["g_per_shocked_nodes"] = round(float(gp_all[:, node_mask_used].mean()), 4)
                    mrec["g_per_normal_nodes"] = round(float(gp_all[:, ~node_mask_used].mean()), 4)
            res["models"][mname] = mrec

        # Summarize 3 seeds
        s_maes = [res["models"][f"FSGPT_3L_s{s}"]["overall"]["MAE"] for s in (42, 43, 44)]
        s_rmses = [res["models"][f"FSGPT_3L_s{s}"]["overall"]["RMSE"] for s in (42, 43, 44)]
        ng_mae = res["models"]["K8_NoGate"]["overall"]["MAE"]
        na_mae = res["models"]["wo_Aug_3L"]["overall"]["MAE"]
        res["fsgpt_3seed_overall_MAE"] = summarize_seeds(s_maes, 4)
        res["fsgpt_3seed_overall_RMSE"] = summarize_seeds(s_rmses, 4)
        res["delta_vs_K8_NoGate"] = summarize_seeds([x - ng_mae for x in s_maes], 4)
        res["delta_vs_wo_Aug"] = summarize_seeds([x - na_mae for x in s_maes], 4)
        res["fsgpt_3seed_g_per"] = summarize_seeds([res["models"][f"FSGPT_3L_s{s}"]["g_per_mean"] for s in (42, 43, 44)], 4)
        if node_mask_used is not None:
            sh_maes = [res["models"][f"FSGPT_3L_s{s}"]["shocked_nodes"]["MAE"] for s in (42, 43, 44)]
            nm_maes = [res["models"][f"FSGPT_3L_s{s}"]["normal_nodes"]["MAE"] for s in (42, 43, 44)]
            ng_sh = res["models"]["K8_NoGate"]["shocked_nodes"]["MAE"]
            ng_nm = res["models"]["K8_NoGate"]["normal_nodes"]["MAE"]
            res["fsgpt_3seed_shocked_nodes_MAE"] = summarize_seeds(sh_maes, 4)
            res["delta_shocked_vs_NoGate"] = summarize_seeds([x - ng_sh for x in sh_maes], 4)
            res["fsgpt_3seed_normal_nodes_MAE"] = summarize_seeds(nm_maes, 4)
            res["delta_normal_vs_NoGate"] = summarize_seeds([x - ng_nm for x in nm_maes], 4)
            res["fsgpt_3seed_g_per_shocked"] = summarize_seeds([res["models"][f"FSGPT_3L_s{s}"]["g_per_shocked_nodes"] for s in (42, 43, 44)], 4)
            res["fsgpt_3seed_g_per_normal"] = summarize_seeds([res["models"][f"FSGPT_3L_s{s}"]["g_per_normal_nodes"] for s in (42, 43, 44)], 4)
        return res

    # Episode 0: Clean baseline on exact same 714 windows
    episodes: List[Dict[str, Any]] = []
    episodes.append(_eval_episode("Clean_PEMS08_Baseline", lambda x, l, y: (x, l, y, None)))

    # Episode A1/A2: City-wide unseen holiday amplitude collapse (-50%, -70%)
    # Shock applies to last 6 hours (72 steps) of long_inputs (including short window) & targets;
    # 7-day-old periodic prior X_per (first 12 steps of long_inputs) remains at normal weekday level!
    for drop_pct, scale in [(50, 0.50), (70, 0.30)]:
        def _make_drop(sc: float):
            def _fn(x, l, y):
                x2 = x * sc
                l2 = l.clone()
                l2[:, -72:, :] = l2[:, -72:, :] * sc
                y2 = y * sc
                return x2, l2, y2, None
            return _fn
        episodes.append(_eval_episode(f"Holiday_Collapse_minus{drop_pct}pct", _make_drop(scale)))

    # Episode B: Localized unseen sensor step drift (+1.5 std on 10% = 17 sensors, 3 random draws)
    rng = np.random.default_rng(2026)
    drift_shift_raw = 1.5 * std_v  # ~218.5 flow units (+1.5 sigma step)
    drift_ep_list = []
    for draw_i in range(3):
        chosen = rng.choice(num_nodes, size=17, replace=False)
        nmask = np.zeros(num_nodes, dtype=bool)
        nmask[chosen] = True
        nmask_t = torch.from_numpy(nmask)
        def _make_drift(mt: torch.Tensor, nm_np: np.ndarray):
            def _fn(x, l, y):
                x2 = x.clone()
                l2 = l.clone()
                y2 = y.clone()
                x2[:, :, mt] = x2[:, :, mt] + drift_shift_raw
                l2[:, -72:, mt] = l2[:, -72:, mt] + drift_shift_raw
                y2[:, :, mt] = y2[:, :, mt] + drift_shift_raw
                return x2, l2, y2, nm_np
            return _fn
        ep = _eval_episode(f"Local_Sensor_Drift_10pct_plus1p5std_draw{draw_i+1}", _make_drift(nmask_t, nmask))
        episodes.append(ep)
        drift_ep_list.append(ep)

    # Build compact CSV summary
    csv_rows = []
    for ep in episodes:
        row = {
            "episode": ep["episode"],
            "d_per_city": ep["d_per_city_mean"],
            "g_per_3seed": ep["fsgpt_3seed_g_per"]["fmt"],
            "K8_NoGate_MAE": ep["models"]["K8_NoGate"]["overall"]["MAE"],
            "wo_Aug_MAE": ep["models"]["wo_Aug_3L"]["overall"]["MAE"],
            "FSGPT_3L_3seed_MAE": ep["fsgpt_3seed_overall_MAE"]["fmt"],
            "Delta_vs_NoGate": ep["delta_vs_K8_NoGate"]["fmt"],
            "Delta_vs_woAug": ep["delta_vs_wo_Aug"]["fmt"],
        }
        if "fsgpt_3seed_shocked_nodes_MAE" in ep:
            row["shocked_NoGate_MAE"] = ep["models"]["K8_NoGate"]["shocked_nodes"]["MAE"]
            row["shocked_FSGPT_MAE"] = ep["fsgpt_3seed_shocked_nodes_MAE"]["fmt"]
            row["delta_shocked_vs_NoGate"] = ep["delta_shocked_vs_NoGate"]["fmt"]
            row["delta_normal_vs_NoGate"] = ep["delta_normal_vs_NoGate"]["fmt"]
            row["g_per_shocked"] = ep["fsgpt_3seed_g_per_shocked"]["fmt"]
            row["g_per_normal"] = ep["fsgpt_3seed_g_per_normal"]["fmt"]
        csv_rows.append(row)

    payload = {
        "dataset": city,
        "dataset_year": "2016 (Jul-Aug, zero real holidays)",
        "scaler_mean": round(mean_v, 4),
        "scaler_std": round(std_v, 4),
        "episodes": episodes,
    }
    write_json(DATA_OUT / "independent_shock_eval.json", payload)
    write_csv(DATA_OUT / "independent_shock_eval.csv", csv_rows)
    print("  -> Saved independent_shock_eval.{json,csv}", flush=True)
    del m_s1, s2_models, tr_ds, te_ds
    gc.collect()
    torch.cuda.empty_cache()
    return payload


# =============================================================================
# PART 4: CHECKPOINT SELECTION & VALIDATION PLATEAU AUDIT (R2-C5)
# =============================================================================
def _parse_val_curve(log_path: Path) -> Dict[int, float]:
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    cur_ep = 0
    val_curve: Dict[int, float] = {}
    for line in txt.splitlines():
        m_ep = re.search(r"Epoch\s+(\d+)\s*/\s*(\d+)", line)
        if m_ep:
            cur_ep = int(m_ep.group(1))
        m_val = re.search(r"val/MAE:\s*([0-9.]+)", line)
        if m_val and cur_ep > 0:
            val_curve[cur_ep] = float(m_val.group(1))
    return val_curve


def run_part_audit() -> Dict[str, Any]:
    print("\n=== [PART 4] Checkpoint Selection & Validation Plateau Audit (R2-C5) ===", flush=True)
    manifest = load_manifest()
    rows: List[Dict[str, Any]] = []
    for city in ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]:
        runs_info = manifest["paper_tables"]["table1_main_results"]["datasets"][city]["runs"]
        for rinfo in runs_info:
            seed = rinfo["seed"]
            ckpt_p = PAPER_ROOT / manifest["checkpoints"]["stage2_v1_main_3L"][f"{city}_s{seed}"]["path"]
            tlogs = sorted(ckpt_p.parent.glob("training_log_*.log"))
            rlog = ckpt_p.parents[1] / "runner.log"
            log_used = tlogs[-1] if tlogs else rlog
            val_curve = _parse_val_curve(log_used)
            if not val_curve and rlog.is_file():
                val_curve = _parse_val_curve(rlog)
            best_ep = min(val_curve, key=val_curve.get)
            best_val = val_curve[best_ep]
            ep200_val = val_curve.get(max(val_curve.keys()))
            last20 = [v for ep, v in val_curve.items() if ep >= max(val_curve.keys()) - 19]
            rows.append({
                "dataset": city,
                "seed": seed,
                "selection_criterion": "min(val/MAE) strictly on validation split",
                "total_epochs": max(val_curve.keys()),
                "best_val_epoch": best_ep,
                "best_val_MAE": round(best_val, 4),
                "final_ep_val_MAE": round(ep200_val, 4),
                "val_gap_final_minus_best": round(ep200_val - best_val, 4),
                "last20ep_val_mean": round(float(np.mean(last20)), 4),
                "last20ep_val_std": round(float(np.std(last20, ddof=1)), 4),
                "test_MAE": rinfo["mae"],
                "test_RMSE": rinfo["rmse"],
                "test_MAPE_pct": rinfo["mape_pct"],
            })

    write_json(DATA_OUT / "checkpoint_selection_audit.json", {"runs": rows})
    write_csv(DATA_OUT / "checkpoint_selection_audit.csv", rows)
    print("  -> Saved checkpoint_selection_audit.{json,csv}", flush=True)
    return {"runs": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "latency", "diagnostics", "slices", "stage1_gate", "shocks", "audit"], default="all")
    args = parser.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() and args.part != "slices" else "cpu")
    print(f"[INFO] Device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)
    t0 = time.perf_counter()

    if args.part in ("all", "audit"):
        run_part_audit()
    if args.part in ("all", "latency"):
        run_part_latency(dev)
    if args.part == "slices":
        run_part_diagnostics(dev, city_diags_only=True)
    elif args.part == "stage1_gate":
        run_part_stage1_gate(dev)
    elif args.part in ("all", "diagnostics"):
        run_part_diagnostics(dev, city_diags_only=False)
    if args.part in ("all", "shocks"):
        run_part_shocks(dev)

    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
