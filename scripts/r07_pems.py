"""Unified BasicTS v1 launcher for Route-07 Stage-1 pretraining and offline-cached GWNet Stage-2."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from basicts import BasicTSLauncher
from basicts.models.DoP import (
    DOP_DATASET_PRESETS,
    EXIT_DIVERGED,
    R07_ALL_STAGE1_ARCHS,
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    R07PretrainConfig,
    R07PretrainForForecasting,
    build_r07_cached_forecast_config,
    build_r07_online_forecast_config,
    build_r07_pretrain_config,
    evaluate_dop_global,
    extract_stage1_feature_cache,
)
from basicts.models.DoP.arch.r07_core import compute_representation_rank_stats
from basicts.models.DoP.r07_protocol import validate_coprime_stride
from basicts.runners.callback import EXIT_PAUSED, GracefulPauseCallback

ARCH_CHOICES = (*R07_ALL_STAGE1_ARCHS, "nopretrain")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _find_best_ckpt(ckpt_root: Path, prefixes: tuple[str, ...]) -> Path:
    for prefix in prefixes:
        cands = sorted(ckpt_root.rglob(f"{prefix}_best_val_MAE.pt"))
        if cands:
            return cands[-1]
    cands = sorted(ckpt_root.rglob("*_best_val_MAE.pt"))
    if cands:
        return cands[-1]
    raise FileNotFoundError(f"Best checkpoint matching {prefixes} not found under {ckpt_root}")


def _load_saved_eval(
    ckpt_dir: Path,
    *,
    dataset_name: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    stage: str = "forecast",
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    metrics_file = ckpt_dir / "test_metrics.json"
    if not metrics_file.is_file():
        metrics_files = sorted(ckpt_dir.rglob("test_metrics.json"))
        metrics_file = metrics_files[-1] if metrics_files else metrics_file
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        out["runner_test_metrics"] = metrics
        out["test_metrics"] = metrics
        out["metrics_file"] = str(metrics_file.resolve())

    pred_file = ckpt_dir / "test_results" / "prediction.npy"
    tgt_file = ckpt_dir / "test_results" / "targets.npy"
    if not pred_file.is_file():
        pred_files = sorted(ckpt_dir.rglob("test_results/prediction.npy"))
        if pred_files:
            pred_file = pred_files[-1]
            tgt_file = pred_file.parent / "targets.npy"
    if pred_file.is_file():
        pred = np.load(pred_file, mmap_mode="r")
        tgt = None
        if tgt_file.is_file():
            tgt = np.load(tgt_file, mmap_mode="r")
        elif stage == "forecast" and dataset_name:
            te_ds = DoPForecastDataset(
                dataset_name=dataset_name,
                mode="test",
                data_file_path=dataset_dir,
                max_eval_samples=max_eval_samples,
            )
            tgt = np.stack([te_ds[i]["targets"] for i in range(len(te_ds))], axis=0)
        if tgt is not None:
            horizons = [3, 6, 12] if pred.ndim == 3 and pred.shape[1] >= 12 else None
            out["global_dop_metrics"] = evaluate_dop_global(pred, tgt, horizons=horizons)
        out["results_dir"] = str(pred_file.parent.resolve())
    return out


def _make_pause_callbacks(
    stop_file: Optional[str],
    status_file: Optional[str],
    enable_graceful_pause: bool = True,
) -> List:
    if not (stop_file or status_file or enable_graceful_pause):
        return []
    return [
        GracefulPauseCallback(
            stop_file=str(Path(stop_file).resolve()) if stop_file else None,
            status_file=str(Path(status_file).resolve()) if status_file else None,
        )
    ]


def _resolve_gpus(gpus_arg: Optional[str]) -> Optional[str]:
    if gpus_arg is None or str(gpus_arg).lower() == "none":
        return None
    return str(gpus_arg)


def _reset_cuda_peak(use_cuda: bool) -> None:
    if use_cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()


def _read_cuda_peak(use_cuda: bool) -> Dict[str, float]:
    if not use_cuda:
        return {"peak_allocated_mib": 0.0, "peak_reserved_mib": 0.0}
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
    }


def _handle_paused_exit(
    stage: str,
    arch: str,
    dataset: str,
    cfg: Any,
    runner: Any,
    run_dir: Path,
    elapsed: float,
    peaks: Dict[str, float],
    use_cuda: bool,
) -> None:
    pause_info = {
        "status": "paused",
        "stage": stage,
        "arch": arch,
        "dataset": dataset,
        "epoch": int(getattr(runner, "epoch", 0)),
        "num_epochs": int(cfg.num_epochs),
        "run_dir": str(run_dir.resolve()),
        "ckpt_dir": str((Path(cfg.ckpt_save_dir) / cfg.md5).resolve()),
        "best_metrics": {k: float(v) for k, v in getattr(runner, "best_metrics", {}).items()},
        "elapsed_seconds": round(elapsed, 3),
        **peaks,
    }
    print(json.dumps(pause_info, indent=2, ensure_ascii=False))
    if use_cuda:
        torch.cuda.empty_cache()
    sys.exit(EXIT_PAUSED)


def _collect_stage1_diagnostics(
    *,
    arch_name: str,
    dataset_name: str,
    dataset_dir: Optional[str],
    best_ckpt: Path,
    model_cfg: R07PretrainConfig,
    max_eval_samples: Optional[int],
    use_cuda: bool,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    diag_cfg = R07PretrainConfig(
        arch_name=model_cfg.arch_name,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        patch_size=model_cfg.patch_size,
        d_model=model_cfg.d_model,
        out_dim=model_cfg.out_dim,
        lev=model_cfg.lev,
        dropout=model_cfg.dropout,
        used_length=model_cfg.used_length,
        use_bf16=False,
        num_spa_layers=model_cfg.num_spa_layers,
        use_regime_gate=model_cfg.use_regime_gate,
        head_dropout=model_cfg.head_dropout,
        mask_unsupervised_last_anchor=bool(getattr(model_cfg, "mask_unsupervised_last_anchor", False)),
    )
    m = R07PretrainForForecasting(diag_cfg).to(dev)
    sd = torch.load(best_ckpt, map_location="cpu")
    m.load_state_dict(sd.get("model_state_dict", sd), strict=True)
    m.eval()

    for mod in m.core.modules():
        if hasattr(mod, "record_diagnostics"):
            mod.record_diagnostics = True

    tr_ds = DoPPretrainDataset(dataset_name=dataset_name, mode="train", data_file_path=dataset_dir)
    va_ds = DoPPretrainDataset(
        dataset_name=dataset_name,
        mode="val",
        data_file_path=dataset_dir,
        max_eval_samples=max_eval_samples,
    )
    scaler = DoPGlobalZScoreScaler()
    scaler.fit(tr_ds.data)
    ld = DataLoader(va_ds, batch_size=min(4, len(va_ds)), shuffle=False, num_workers=0)
    h_chunks = []
    with torch.no_grad():
        for b_idx, batch in enumerate(ld):
            inp = scaler.transform(batch["inputs"].to(dev))
            ts = batch["inputs_timestamps"].to(dev)
            if b_idx == 0:
                _ = m(inp, ts)
            h_chunks.append(m.encode_last_patch(inp, ts).cpu())
            if b_idx >= 7:
                break
    diag = m.core.get_diagnostics()
    if h_chunks:
        diag["h_last_rank_stats"] = compute_representation_rank_stats(torch.cat(h_chunks, dim=0))
    diag["params"] = sum(p.numel() for p in m.parameters())
    del m
    if use_cuda:
        torch.cuda.empty_cache()
    return diag


def run_pretrain(args: argparse.Namespace) -> Dict[str, Any]:
    if args.arch == "nopretrain":
        raise ValueError("--arch nopretrain does not support --stage pretrain")
    validate_coprime_stride(args.train_stride, steps_per_day=288, name="train_stride", check_week=True)
    validate_coprime_stride(args.val_stride, steps_per_day=288, name="val_stride", check_week=True)
    preset = DOP_DATASET_PRESETS[args.dataset]
    epochs = preset["pretrain_epochs"] if args.pretrain_epochs is None else args.pretrain_epochs
    bs = preset["pretrain_batch_size"] if args.batch_size is None else args.batch_size
    if args.stage == "pretrain" and args.run_dir:
        ckpt_dir = str(Path(args.run_dir).resolve())
    else:
        ckpt_dir = f"checkpoints/R07Pretrain/{args.arch}_{args.dataset}_ep{epochs}_s{args.seed}"

    gpus = _resolve_gpus(args.gpus)
    stop_file = args.stop_file or args.pause_flag
    cfg = build_r07_pretrain_config(
        arch_name=args.arch,
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        d_model=args.d_model,
        out_dim=args.out_dim,
        lev=args.lev,
        dropout=args.dropout,
        used_length=args.used_length,
        use_bf16=args.bf16,
        num_spa_layers=args.num_spa_layers,
        use_regime_gate=bool(args.use_regime_gate),
        head_dropout=float(args.head_dropout),
        rep_reg_weight=float(args.rep_reg_weight),
        tail_loss_weight=float(args.tail_loss_weight),
        tail_steps=int(args.tail_steps),
        mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
        train_stride=args.train_stride,
        val_stride=args.val_stride,
        num_epochs=epochs,
        batch_size=bs,
        seed=args.seed,
        gpus=gpus,
        ckpt_save_dir=ckpt_dir,
        eval_every_epoch=args.eval_every_epoch,
        save_results=args.save_results,
        max_train_samples=args.max_samples,
        max_eval_samples=args.max_samples,
        extra_callbacks=_make_pause_callbacks(stop_file, args.status_file, enable_graceful_pause=True),
    )

    use_cuda = cfg.gpus is not None and torch.cuda.is_available()
    _reset_cuda_peak(use_cuda)
    t0 = time.perf_counter()
    runner = BasicTSLauncher.launch_training(cfg)
    wall_s = round(time.perf_counter() - t0, 3)
    peaks = _read_cuda_peak(use_cuda)

    run_dir = Path(ckpt_dir).resolve()
    if runner is not None and getattr(runner, "paused_by_user", False):
        _handle_paused_exit("pretrain", args.arch, args.dataset, cfg, runner, run_dir, wall_s, peaks, use_cuda)
    if runner is not None and getattr(runner, "diverged_abort", False):
        abort_info = {
            "status": "diverged",
            "stage": "pretrain",
            "arch": args.arch,
            "dataset": args.dataset,
            "epoch": int(getattr(runner, "epoch", 0)),
            "num_epochs": int(cfg.num_epochs),
            "reason": getattr(runner, "divergence_reason", "unknown"),
            "best_metrics": {k: float(v) for k, v in getattr(runner, "best_metrics", {}).items()},
            "run_dir": str(run_dir),
            "ckpt_dir": str((run_dir / cfg.md5).resolve()),
            "elapsed_seconds": round(wall_s, 3),
            **peaks,
        }
        _atomic_write_json(run_dir / "divergence_abort.json", abort_info)
        print(json.dumps(abort_info, indent=2, ensure_ascii=False))
        if use_cuda:
            torch.cuda.empty_cache()
        sys.exit(EXIT_DIVERGED)

    del runner
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    md5_dir = (run_dir / cfg.md5).resolve()
    best_ckpt = _find_best_ckpt(
        md5_dir if md5_dir.is_dir() else run_dir,
        ("R07PretrainForForecasting", "DoPPretrainForForecasting"),
    )
    diag = _collect_stage1_diagnostics(
        arch_name=args.arch,
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        best_ckpt=best_ckpt,
        model_cfg=cfg.model_config,
        max_eval_samples=args.max_samples,
        use_cuda=use_cuda,
    )
    _atomic_write_json(run_dir / "stage1_diagnostics.json", diag)

    res: Dict[str, Any] = {
        "stage": "pretrain",
        "arch": args.arch,
        "dataset": args.dataset,
        "d_model": args.d_model,
        "out_dim": args.out_dim,
        "lev": args.lev,
        "use_bf16": bool(cfg.model_config.use_bf16),
        "params": diag["params"],
        "epochs": epochs,
        "batch_size": bs,
        "train_stride": args.train_stride,
        "seed": args.seed,
        "wall_s": wall_s,
        "elapsed_seconds": wall_s,
        **peaks,
        "run_dir": str(run_dir),
        "ckpt_dir": str(md5_dir),
        "md5": str(cfg.md5),
        "best_ckpt": str(best_ckpt.resolve()),
        "diagnostics": diag,
    }
    res.update(
        _load_saved_eval(
            md5_dir if md5_dir.is_dir() else run_dir,
            dataset_name=args.dataset,
            dataset_dir=args.dataset_dir,
            stage="pretrain",
            max_eval_samples=args.max_samples,
        )
    )
    if args.stage == "pretrain" and args.run_dir:
        _atomic_write_json(run_dir / "benchmark_summary.json", res)
    return res


def run_forecast(args: argparse.Namespace, pretrain_ckpt: Optional[str]) -> Dict[str, Any]:
    preset = DOP_DATASET_PRESETS[args.dataset]
    epochs = preset["forecast_epochs"] if args.forecast_epochs is None else args.forecast_epochs
    bs = preset["forecast_batch_size"] if args.batch_size is None else args.batch_size
    if args.stage == "forecast" and args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = Path(f"checkpoints/R07Forecast/{args.arch}_{args.dataset}_ep{epochs}_s{args.seed}").resolve()
    ckpt_dir = str(run_dir)

    gpus = _resolve_gpus(args.gpus)
    stop_file = args.stop_file or args.pause_flag
    use_cuda = gpus is not None and torch.cuda.is_available()
    forecast_mode = str(getattr(args, "forecast_mode", "cached")).lower()
    if args.arch == "nopretrain" and forecast_mode == "online":
        raise ValueError("--forecast-mode online is not supported for --arch nopretrain")

    cache_dir: Optional[Path] = None
    cache_meta: Optional[Dict[str, Any]] = None
    if forecast_mode == "online":
        if not pretrain_ckpt:
            raise ValueError("--pretrain-ckpt or --pretrain-run-dir is required for --forecast-mode online")
        effective_bf16 = bool(args.bf16) if args.bf16 is not None else (args.arch.lower() != "dop_opt")
        if args.online_eval_cache:
            cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (run_dir / "eval_feature_cache")
            cache_meta = extract_stage1_feature_cache(
                arch_name=args.arch,
                dataset_name=args.dataset,
                pretrain_ckpt=pretrain_ckpt,
                cache_dir=cache_dir,
                dataset_dir=args.dataset_dir,
                d_model=args.d_model,
                out_dim=args.out_dim,
                lev=args.lev,
                dropout=args.dropout,
                used_length=args.used_length,
                num_spa_layers=args.num_spa_layers,
                use_regime_gate=bool(args.use_regime_gate),
                head_dropout=float(args.head_dropout),
                mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
                use_bf16=effective_bf16,
                batch_size=max(8, min(32, bs)),
                device="cuda:0" if use_cuda else "cpu",
                save_dtype="float32",
                splits=("val", "test"),
                max_train_samples=args.max_samples,
                max_eval_samples=args.max_samples,
            )
        cfg = build_r07_online_forecast_config(
            arch_name=args.arch,
            dataset_name=args.dataset,
            pretrain_ckpt=pretrain_ckpt,
            dataset_dir=args.dataset_dir,
            d_model=args.d_model,
            out_dim=args.out_dim,
            lev=args.lev,
            pretrain_dropout=args.dropout,
            used_length=args.used_length,
            num_spa_layers=args.num_spa_layers,
            use_regime_gate=bool(args.use_regime_gate),
            head_dropout=float(args.head_dropout),
            mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
            use_bf16=args.bf16,
            freeze_pretrain_eval=bool(args.freeze_pretrain_eval),
            hidden_feature_dropout=float(args.hidden_feature_dropout),
            hidden_modality_dropout=float(args.hidden_modality_dropout),
            hidden_noise_std=float(args.hidden_noise_std),
            hidden_mult_noise_std=float(args.hidden_mult_noise_std),
            lr_schedule=args.lr_schedule,
            eval_cache_dir=str(cache_dir) if cache_dir is not None else None,
            preload_eval_cache=True,
            num_workers=int(args.num_workers),
            num_epochs=epochs,
            batch_size=bs,
            seed=args.seed,
            gpus=gpus,
            ckpt_save_dir=ckpt_dir,
            eval_every_epoch=args.eval_every_epoch,
            save_results=not args.no_save_forecast_results,
            max_train_samples=args.max_samples,
            max_eval_samples=args.max_samples,
            extra_callbacks=_make_pause_callbacks(stop_file, args.status_file, enable_graceful_pause=True),
        )
    else:
        if args.arch != "nopretrain":
            if not pretrain_ckpt:
                raise ValueError("--pretrain-ckpt or --pretrain-run-dir is required unless --arch nopretrain")
            cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (run_dir / "feature_cache")
            k_rep = max(1, int(args.train_cache_replicas))
            cache_bf16 = bool(args.bf16) if args.bf16 is not None else (k_rep > 1)
            cache_meta = extract_stage1_feature_cache(
                arch_name=args.arch,
                dataset_name=args.dataset,
                pretrain_ckpt=pretrain_ckpt,
                cache_dir=cache_dir,
                dataset_dir=args.dataset_dir,
                d_model=args.d_model,
                out_dim=args.out_dim,
                lev=args.lev,
                dropout=args.dropout,
                used_length=args.used_length,
                num_spa_layers=args.num_spa_layers,
                use_regime_gate=bool(args.use_regime_gate),
                head_dropout=float(args.head_dropout),
                mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
                train_cache_replicas=k_rep,
                save_prior=bool(args.use_conflict_gate),
                use_bf16=cache_bf16,
                device="cuda:0" if use_cuda else "cpu",
                save_dtype="float16",
                max_train_samples=args.max_samples,
                max_eval_samples=args.max_samples,
            )

        cfg = build_r07_cached_forecast_config(
            dataset_name=args.dataset,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            dataset_dir=args.dataset_dir,
            hidden_dim=args.out_dim,
            hidden_feature_dropout=float(args.hidden_feature_dropout),
            hidden_modality_dropout=float(args.hidden_modality_dropout),
            hidden_noise_std=float(args.hidden_noise_std),
            hidden_mult_noise_std=float(args.hidden_mult_noise_std),
            use_conflict_gate=bool(args.use_conflict_gate),
            conflict_aug_prob=float(args.conflict_aug_prob),
            conflict_gate_mode=str(args.conflict_gate_mode),
            lr_schedule=args.lr_schedule,
            preload_cache=bool(args.preload_cache),
            num_workers=int(args.num_workers),
            num_epochs=epochs,
            batch_size=bs,
            seed=args.seed,
            gpus=gpus,
            ckpt_save_dir=ckpt_dir,
            eval_every_epoch=args.eval_every_epoch,
            save_results=not args.no_save_forecast_results,
            max_train_samples=args.max_samples,
            max_eval_samples=args.max_samples,
            extra_callbacks=_make_pause_callbacks(stop_file, args.status_file, enable_graceful_pause=True),
        )

    _reset_cuda_peak(use_cuda)
    t0 = time.perf_counter()
    runner = BasicTSLauncher.launch_training(cfg)
    wall_s = round(time.perf_counter() - t0, 3)
    peaks = _read_cuda_peak(use_cuda)

    if runner is not None and getattr(runner, "paused_by_user", False):
        _handle_paused_exit("forecast", args.arch, args.dataset, cfg, runner, run_dir, wall_s, peaks, use_cuda)

    md5_dir = (run_dir / cfg.md5).resolve()
    best_ckpt = _find_best_ckpt(
        md5_dir if md5_dir.is_dir() else run_dir,
        ("R07CachedForecastForForecasting", "R07OnlineForecastForForecasting"),
    )
    res: Dict[str, Any] = {
        "stage": "forecast",
        "arch": args.arch,
        "dataset": args.dataset,
        "epochs": epochs,
        "batch_size": bs,
        "seed": args.seed,
        "forecast_mode": forecast_mode,
        "cached_mode": forecast_mode == "cached" and args.arch != "nopretrain",
        "hidden_feature_dropout": float(args.hidden_feature_dropout),
        "hidden_modality_dropout": float(args.hidden_modality_dropout),
        "hidden_noise_std": float(args.hidden_noise_std),
        "hidden_mult_noise_std": float(args.hidden_mult_noise_std),
        "use_conflict_gate": bool(args.use_conflict_gate),
        "conflict_aug_prob": float(args.conflict_aug_prob),
        "conflict_gate_mode": str(args.conflict_gate_mode),
        "lr_schedule": args.lr_schedule,
        "mask_unsupervised_last_anchor": bool(args.mask_unsupervised_last_anchor),
        "train_cache_replicas": int(args.train_cache_replicas) if forecast_mode == "cached" else None,
        "freeze_pretrain_eval": bool(args.freeze_pretrain_eval) if forecast_mode == "online" else None,
        "preload_cache": bool(args.preload_cache) if forecast_mode == "cached" else None,
        "pretrain_ckpt": str(Path(pretrain_ckpt).resolve()) if pretrain_ckpt else None,
        "cache_extract_sec": cache_meta.get("extract_sec") if cache_meta else 0.0,
        "cache_cleaned": False,
        "wall_s": wall_s,
        "elapsed_seconds": wall_s,
        **peaks,
        "run_dir": str(run_dir),
        "ckpt_dir": str(md5_dir),
        "md5": str(cfg.md5),
        "best_ckpt": str(best_ckpt.resolve()),
        "paper_metrics": preset["paper_metrics"],
    }
    res.update(
        _load_saved_eval(
            md5_dir if md5_dir.is_dir() else run_dir,
            dataset_name=args.dataset,
            dataset_dir=args.dataset_dir,
            stage="forecast",
            max_eval_samples=args.max_samples,
        )
    )

    if args.cleanup_cache and cache_dir is not None:
        removed = []
        for split in ("train", "val", "test"):
            for suffix in ("h_last.npy", "y_prior.npy"):
                f_npy = cache_dir / f"{split}_{suffix}"
                if f_npy.is_file():
                    f_npy.unlink()
                    removed.append(f_npy.name)
        res["cache_cleaned"] = True
        res["cache_removed_files"] = removed

    if args.stage == "forecast" and args.run_dir:
        _atomic_write_json(run_dir / "benchmark_summary.json", res)
    return res


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Route-07 Stage-1 or Cached-GWNet Stage-2 in BasicTS v1.")
    ap.add_argument("--arch", choices=ARCH_CHOICES, default="r7c_spa_framelet")
    ap.add_argument("--dataset", choices=sorted(DOP_DATASET_PRESETS.keys()), default="PEMS08")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--stage", choices=("pretrain", "forecast", "both"), default="both")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--out-dim", type=int, default=96)
    ap.add_argument("--lev", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--used-length", type=int, default=None)
    ap.add_argument("--bf16", dest="bf16", action="store_true", default=None)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--val-stride", type=int, default=1)
    ap.add_argument("--num-spa-layers", type=int, default=2)
    ap.add_argument("--use-regime-gate", action="store_true")
    ap.add_argument("--head-dropout", type=float, default=0.0)
    ap.add_argument("--rep-reg-weight", type=float, default=0.0)
    ap.add_argument("--tail-loss-weight", type=float, default=1.0)
    ap.add_argument("--tail-steps", type=int, default=288)
    ap.add_argument("--mask-unsupervised-last-anchor", action="store_true")
    ap.add_argument("--pretrain-ckpt", type=str, default=None)
    ap.add_argument("--pretrain-run-dir", type=str, default=None)
    ap.add_argument("--forecast-mode", choices=("cached", "online"), default="cached")
    ap.add_argument("--hidden-feature-dropout", type=float, default=0.0)
    ap.add_argument("--hidden-modality-dropout", type=float, default=0.0)
    ap.add_argument("--hidden-noise-std", type=float, default=0.0)
    ap.add_argument("--hidden-mult-noise-std", type=float, default=0.0)
    ap.add_argument("--use-conflict-gate", action="store_true")
    ap.add_argument("--conflict-aug-prob", type=float, default=0.0)
    ap.add_argument(
        "--conflict-gate-mode",
        choices=("legacy", "shared_v2", "channel_v2"),
        default="legacy",
    )
    ap.add_argument("--lr-schedule", choices=("dop_legacy", "bs32_step"), default="dop_legacy")
    ap.add_argument("--train-cache-replicas", type=int, default=1)
    ap.add_argument("--freeze-pretrain-eval", action="store_true")
    ap.add_argument("--preload-cache", action="store_true")
    ap.add_argument("--online-eval-cache", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument("--cleanup-cache", action="store_true")
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--pretrain-epochs", type=int, default=None)
    ap.add_argument("--forecast-epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpus", type=str, default="0")
    ap.add_argument("--eval-every-epoch", action="store_true")
    ap.add_argument("--save-results", action="store_true")
    ap.add_argument("--no-save-forecast-results", action="store_true")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--stop-file", type=str, default=None)
    ap.add_argument("--pause-flag", type=str, default=None)
    ap.add_argument("--status-file", type=str, default=None)
    ap.add_argument("--summary-json", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    num_threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    torch.set_num_threads(max(1, num_threads))
    summary: Dict[str, Any] = {"arch": args.arch, "dataset": args.dataset, "stage": args.stage, "runs": []}

    pretrain_ckpt = args.pretrain_ckpt
    if args.stage in ("pretrain", "both"):
        r_pre = run_pretrain(args)
        summary["runs"].append(r_pre)
        pretrain_ckpt = r_pre["best_ckpt"]

    if args.stage in ("forecast", "both"):
        if args.arch != "nopretrain" and not pretrain_ckpt and args.pretrain_run_dir:
            pretrain_ckpt = str(
                _find_best_ckpt(
                    Path(args.pretrain_run_dir).resolve(),
                    ("R07PretrainForForecasting", "DoPPretrainForForecasting"),
                )
            )
        r_for = run_forecast(args, pretrain_ckpt)
        summary["runs"].append(r_for)

    payload = json.dumps(summary, indent=2, ensure_ascii=False)
    print(payload)
    if args.summary_json:
        _atomic_write_json(Path(args.summary_json), summary)


if __name__ == "__main__":
    main()
