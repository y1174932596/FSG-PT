"""Unified BasicTS v1 launcher for FSG-PT v1.0.0 Stage-1 pretraining and Stage-2 forecasting."""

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
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    evaluate_dop_global,
)
from basicts.models.FSGPT import (
    EXIT_DIVERGED,
    FSGPT_DATASET_PRESETS,
    MODEL_ID,
    MODEL_VERSION,
    FSGPTPretrainConfig,
    FSGPTPretrainForForecasting,
    build_fsgpt_cached_forecast_config,
    build_fsgpt_online_forecast_config,
    build_fsgpt_pretrain_config,
    compute_representation_rank_stats,
    extract_fsgpt_stage1_cache,
    load_fsgpt_stage1_state_dict,
    validate_coprime_stride,
)
from basicts.runners.callback import EXIT_PAUSED, GracefulPauseCallback


def _parse_aug_mix(raw: str) -> tuple:
    parts = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if len(parts) != 3 or any(x < 0.0 for x in parts) or sum(parts) <= 0.0:
        raise ValueError(f"--conflict-aug-mix must be 3 non-negative comma-separated floats, got {raw!r}")
    s = sum(parts)
    return (parts[0] / s, parts[1] / s, parts[2] / s)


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
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
    }


def _handle_paused_exit(
    stage: str,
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
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "stage": stage,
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
    dataset_name: str,
    dataset_dir: Optional[str],
    best_ckpt: Path,
    model_cfg: FSGPTPretrainConfig,
    max_eval_samples: Optional[int],
    use_cuda: bool,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    diag_cfg = FSGPTPretrainConfig(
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
        head_dropout=model_cfg.head_dropout,
        mask_unsupervised_last_anchor=bool(model_cfg.mask_unsupervised_last_anchor),
    )
    m = FSGPTPretrainForForecasting(diag_cfg).to(dev)
    load_fsgpt_stage1_state_dict(m.core, best_ckpt, allow_cross_city=False)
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
    if args.nopretrain:
        raise ValueError("--nopretrain does not support --stage pretrain")
    validate_coprime_stride(args.train_stride, steps_per_day=288, name="train_stride", check_week=True)
    validate_coprime_stride(args.val_stride, steps_per_day=288, name="val_stride", check_week=True)
    preset = FSGPT_DATASET_PRESETS[args.dataset]
    epochs = 40 if args.pretrain_epochs is None else args.pretrain_epochs
    bs = preset["pretrain_batch_size"] if args.batch_size is None else args.batch_size
    if args.stage == "pretrain" and args.run_dir:
        ckpt_dir = str(Path(args.run_dir).resolve())
    else:
        ckpt_dir = f"checkpoints/FSGPTPretrain/fsgpt_{args.num_spa_layers}L_{args.dataset}_ep{epochs}_s{args.seed}"

    gpus = _resolve_gpus(args.gpus)
    stop_file = args.stop_file or args.pause_flag
    cfg = build_fsgpt_pretrain_config(
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        d_model=args.d_model,
        out_dim=args.out_dim,
        lev=args.lev,
        dropout=args.dropout,
        used_length=args.used_length,
        use_bf16=args.bf16,
        num_spa_layers=args.num_spa_layers,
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
        _handle_paused_exit("pretrain", args.dataset, cfg, runner, run_dir, wall_s, peaks, use_cuda)
    if runner is not None and getattr(runner, "diverged_abort", False):
        abort_info = {
            "status": "diverged",
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "stage": "pretrain",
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
        ("FSGPTPretrainForForecasting", "R07PretrainForForecasting"),
    )
    diag = _collect_stage1_diagnostics(
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        best_ckpt=best_ckpt,
        model_cfg=cfg.model_config,
        max_eval_samples=args.max_samples,
        use_cuda=use_cuda,
    )
    _atomic_write_json(run_dir / "stage1_diagnostics.json", diag)

    res: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "stage": "pretrain",
        "dataset": args.dataset,
        "d_model": args.d_model,
        "out_dim": args.out_dim,
        "lev": args.lev,
        "num_spa_layers": args.num_spa_layers,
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
    preset = FSGPT_DATASET_PRESETS[args.dataset]
    epochs = preset["forecast_epochs"] if args.forecast_epochs is None else args.forecast_epochs
    bs = 32 if args.batch_size is None else args.batch_size
    if args.stage == "forecast" and args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        tag = "nopretrain" if args.nopretrain else f"fsgpt_{args.num_spa_layers}L"
        run_dir = Path(f"checkpoints/FSGPTForecast/{tag}_{args.dataset}_ep{epochs}_s{args.seed}").resolve()
    ckpt_dir = str(run_dir)

    gpus = _resolve_gpus(args.gpus)
    stop_file = args.stop_file or args.pause_flag
    use_cuda = gpus is not None and torch.cuda.is_available()
    forecast_mode = str(args.forecast_mode).lower()
    if args.nopretrain and forecast_mode == "online":
        raise ValueError("--forecast-mode online is not supported with --nopretrain")

    cache_dir: Optional[Path] = None
    cache_meta: Optional[Dict[str, Any]] = None
    if forecast_mode == "online":
        if not pretrain_ckpt:
            raise ValueError("--pretrain-ckpt or --pretrain-run-dir is required for --forecast-mode online")
        if args.online_eval_cache:
            cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (run_dir / "eval_feature_cache")
            cache_meta = extract_fsgpt_stage1_cache(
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
                head_dropout=float(args.head_dropout),
                mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
                allow_cross_city_load=bool(args.allow_cross_city_load),
                train_cache_replicas=1,
                save_prior=bool(args.use_conflict_gate),
                use_bf16=bool(args.bf16),
                batch_size=max(8, min(32, bs)),
                device="cuda:0" if use_cuda else "cpu",
                save_dtype="float32",
                splits=("val", "test"),
                max_train_samples=args.max_samples,
                max_eval_samples=args.max_samples,
            )
        cfg = build_fsgpt_online_forecast_config(
            dataset_name=args.dataset,
            pretrain_ckpt=pretrain_ckpt,
            dataset_dir=args.dataset_dir,
            d_model=args.d_model,
            out_dim=args.out_dim,
            lev=args.lev,
            pretrain_dropout=args.dropout,
            used_length=args.used_length,
            num_spa_layers=args.num_spa_layers,
            head_dropout=float(args.head_dropout),
            mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
            allow_cross_city_load=bool(args.allow_cross_city_load),
            use_bf16=bool(args.bf16),
            freeze_pretrain_eval=bool(args.freeze_pretrain_eval),
            hidden_feature_dropout=float(args.hidden_feature_dropout),
            hidden_modality_dropout=float(args.hidden_modality_dropout),
            hidden_noise_std=float(args.hidden_noise_std),
            hidden_mult_noise_std=float(args.hidden_mult_noise_std),
            use_conflict_gate=bool(args.use_conflict_gate),
            conflict_aug_prob=float(args.conflict_aug_prob),
            conflict_aug_mix=_parse_aug_mix(args.conflict_aug_mix),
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
        if not args.nopretrain:
            if not pretrain_ckpt:
                raise ValueError("--pretrain-ckpt or --pretrain-run-dir is required unless --nopretrain")
            cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (run_dir / "feature_cache")
            k_rep = max(1, int(args.train_cache_replicas))
            cache_meta = extract_fsgpt_stage1_cache(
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
                head_dropout=float(args.head_dropout),
                mask_unsupervised_last_anchor=bool(args.mask_unsupervised_last_anchor),
                allow_cross_city_load=bool(args.allow_cross_city_load),
                train_cache_replicas=k_rep,
                save_prior=bool(args.use_conflict_gate),
                use_bf16=bool(args.bf16),
                device="cuda:0" if use_cuda else "cpu",
                save_dtype="float16",
                max_train_samples=args.max_samples,
                max_eval_samples=args.max_samples,
            )

        cfg = build_fsgpt_cached_forecast_config(
            dataset_name=args.dataset,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            dataset_dir=args.dataset_dir,
            hidden_dim=args.out_dim,
            hidden_feature_dropout=float(args.hidden_feature_dropout),
            hidden_modality_dropout=float(args.hidden_modality_dropout),
            hidden_noise_std=float(args.hidden_noise_std),
            hidden_mult_noise_std=float(args.hidden_mult_noise_std),
            use_conflict_gate=bool(args.use_conflict_gate) and (not args.nopretrain),
            conflict_aug_prob=float(args.conflict_aug_prob) if (not args.nopretrain) else 0.0,
            conflict_aug_mix=_parse_aug_mix(args.conflict_aug_mix),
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
        _handle_paused_exit("forecast", args.dataset, cfg, runner, run_dir, wall_s, peaks, use_cuda)

    md5_dir = (run_dir / cfg.md5).resolve()
    best_ckpt = _find_best_ckpt(
        md5_dir if md5_dir.is_dir() else run_dir,
        ("FSGPTCachedForecastForForecasting", "FSGPTOnlineForecastForForecasting"),
    )
    res: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "stage": "forecast",
        "nopretrain": bool(args.nopretrain),
        "dataset": args.dataset,
        "num_spa_layers": args.num_spa_layers,
        "epochs": epochs,
        "batch_size": bs,
        "seed": args.seed,
        "forecast_mode": forecast_mode,
        "use_conflict_gate": bool(args.use_conflict_gate) and (not args.nopretrain),
        "conflict_aug_prob": float(args.conflict_aug_prob) if (not args.nopretrain) else 0.0,
        "conflict_aug_mix": list(_parse_aug_mix(args.conflict_aug_mix)),
        "lr_schedule": args.lr_schedule,
        "mask_unsupervised_last_anchor": bool(args.mask_unsupervised_last_anchor),
        "allow_cross_city_load": bool(args.allow_cross_city_load),
        "train_cache_replicas": int(args.train_cache_replicas) if forecast_mode == "cached" else None,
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
    ap = argparse.ArgumentParser(
        description=f"Run {MODEL_ID} {MODEL_VERSION} Stage-1 pretraining and Stage-2 forecasting in BasicTS v1."
    )
    ap.add_argument("--dataset", choices=sorted(FSGPT_DATASET_PRESETS.keys()), default="PEMS08")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--stage", choices=("pretrain", "forecast", "both"), default="both")
    ap.add_argument("--nopretrain", action="store_true")
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--out-dim", type=int, default=96)
    ap.add_argument("--lev", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--used-length", type=int, default=2016)
    ap.add_argument("--bf16", dest="bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--val-stride", type=int, default=1)
    ap.add_argument("--num-spa-layers", type=int, default=3)
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--rep-reg-weight", type=float, default=0.5)
    ap.add_argument("--tail-loss-weight", type=float, default=2.5)
    ap.add_argument("--tail-steps", type=int, default=288)
    ap.add_argument(
        "--mask-unsupervised-last-anchor",
        dest="mask_unsupervised_last_anchor",
        action="store_true",
        default=True,
    )
    ap.add_argument("--no-mask-unsupervised-last-anchor", dest="mask_unsupervised_last_anchor", action="store_false")
    ap.add_argument("--pretrain-ckpt", type=str, default=None)
    ap.add_argument("--pretrain-run-dir", type=str, default=None)
    ap.add_argument("--allow-cross-city-load", action="store_true")
    ap.add_argument("--forecast-mode", choices=("cached", "online"), default="cached")
    ap.add_argument("--hidden-feature-dropout", type=float, default=0.0)
    ap.add_argument("--hidden-modality-dropout", type=float, default=0.0)
    ap.add_argument("--hidden-noise-std", type=float, default=0.0)
    ap.add_argument("--hidden-mult-noise-std", type=float, default=0.0)
    ap.add_argument("--use-conflict-gate", dest="use_conflict_gate", action="store_true", default=True)
    ap.add_argument("--no-conflict-gate", dest="use_conflict_gate", action="store_false")
    ap.add_argument("--conflict-aug-prob", type=float, default=0.15)
    ap.add_argument("--conflict-aug-mix", type=str, default="0.4,0.3,0.3")
    ap.add_argument("--lr-schedule", choices=("bs32_step", "dop_legacy"), default="bs32_step")
    ap.add_argument("--train-cache-replicas", type=int, default=8)
    ap.add_argument("--freeze-pretrain-eval", action="store_true")
    ap.add_argument("--preload-cache", dest="preload_cache", action="store_true", default=True)
    ap.add_argument("--no-preload-cache", dest="preload_cache", action="store_false")
    ap.add_argument("--online-eval-cache", action="store_true")
    ap.add_argument("--num-workers", type=int, default=2)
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
    summary: Dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "dataset": args.dataset,
        "stage": args.stage,
        "runs": [],
    }

    pretrain_ckpt = args.pretrain_ckpt
    if args.stage in ("pretrain", "both"):
        r_pre = run_pretrain(args)
        summary["runs"].append(r_pre)
        pretrain_ckpt = r_pre["best_ckpt"]

    if args.stage in ("forecast", "both"):
        if (not args.nopretrain) and (not pretrain_ckpt) and args.pretrain_run_dir:
            pretrain_ckpt = str(
                _find_best_ckpt(
                    Path(args.pretrain_run_dir).resolve(),
                    ("FSGPTPretrainForForecasting", "R07PretrainForForecasting"),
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
