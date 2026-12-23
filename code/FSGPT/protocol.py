"""FSG-PT v1.0.0 training/evaluation taskflows, K-replica feature cache extractor, and config builders."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import LRScheduler, MultiStepLR
from torch.utils.data import DataLoader

from basicts.configs import BasicTSForecastingConfig
from basicts.data.base_dataset import BasicTSDataset
from basicts.models.DoP.config.dop_config import DOP_DATASET_PRESETS
from basicts.models.DoP.data import (
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    _build_dop_window_indices,
    _load_contiguous_v1_series,
    _normalize_mode,
)
from basicts.models.DoP.protocol import (
    DoPPretrainTaskFlow,
    DoPRescaleBeforeLossCallback,
    _dop_null_mask,
    dop_masked_mae,
    dop_masked_mape,
    dop_masked_rmse,
)
from basicts.runners.callback import (
    BasicTSCallback,
    CurriculumLearning,
    GradientClipping,
)
from basicts.runners.taskflow import BasicTSTaskFlow
from basicts.utils.constants import BasicTSMode

from .arch.fsgpt_arch import (
    FSGPTCachedForecastForForecasting,
    FSGPTOnlineForecastForForecasting,
    FSGPTPretrainForForecasting,
)
from .arch.fsgpt_core import MODEL_ID, MODEL_VERSION, load_fsgpt_stage1_state_dict
from .config.fsgpt_config import (
    FSGPTCachedForecastConfig,
    FSGPTOnlineForecastConfig,
    FSGPTPretrainConfig,
)

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner

FSGPT_DATASET_PRESETS = DOP_DATASET_PRESETS
EXIT_DIVERGED = 43


def validate_coprime_stride(
    stride: int,
    steps_per_day: int = 288,
    *,
    name: str = "train_stride",
    check_week: bool = True,
) -> int:
    """Enforce PIT-D2 coprime stride guard so discrete tod_pe / dow_pe slots never go untrained."""
    s = int(stride)
    if s < 1:
        raise ValueError(f"{name} must be >= 1, got {s}")
    if s == 1:
        return s
    period = int(steps_per_day) * (7 if check_week else 1)
    g_day = math.gcd(s, int(steps_per_day))
    g_per = math.gcd(s, period)
    if g_day != 1 or g_per != 1:
        raise ValueError(
            f"[PIT-D2 guard] {name}={s} is NOT coprime with steps_per_day={steps_per_day} "
            f"(gcd={g_day}) / week_period={period} (gcd={g_per}); "
            f"untrained tod_pe/dow_pe slots would corrupt test evaluation. "
            f"Use stride=1 or a coprime stride such as 5, 11, 13, 17, 19."
        )
    return s


def fsgpt_pretrain_loss(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    targets_mask: Optional[torch.Tensor] = None,
    rep_reg_loss: Optional[torch.Tensor] = None,
    tail_loss_weight: float = 1.0,
    tail_steps: int = 288,
) -> torch.Tensor:
    """Masked MAE with optional tail-patch emphasis and anti-collapse rep_reg_loss (train only)."""
    tail_w = float(tail_loss_weight)
    if tail_w > 1.0 and prediction.ndim == 3 and prediction.shape[1] > int(tail_steps):
        clean_targets = torch.where(targets < 1e-4, torch.zeros_like(targets), targets)
        mask = (clean_targets != 0.0) if targets_mask is None else targets_mask
        mask_f = mask.float()
        t_len = prediction.shape[1]
        t_tail = min(t_len, max(1, int(tail_steps)))
        step_w = torch.ones((1, t_len, 1), device=prediction.device, dtype=prediction.dtype)
        step_w[:, -t_tail:, :] = tail_w
        w_mask = mask_f * step_w
        w_mask = w_mask / torch.mean(w_mask).clamp_min(1e-8)
        loss_t = torch.abs(prediction - clean_targets) * w_mask
        loss_t = torch.where(torch.isnan(loss_t), torch.zeros_like(loss_t), loss_t)
        base_loss = torch.mean(loss_t)
    else:
        base_loss = dop_masked_mae(prediction, targets, targets_mask)
    if rep_reg_loss is not None:
        return base_loss + rep_reg_loss.to(device=base_loss.device, dtype=base_loss.dtype)
    return base_loss


def _resolve_stage2_lr_scheduler(lr_schedule: str) -> Tuple[Any, Dict[str, Any]]:
    key = str(lr_schedule or "bs32_step").lower()
    if key == "dop_legacy":
        return MultiStepLR, {"milestones": [1, 18, 36, 54, 72], "gamma": 0.5}
    if key == "bs32_step":
        return MultiStepLR, {"milestones": [1, 75, 115, 150, 175], "gamma": 0.5}
    raise ValueError(f"Unknown Stage-2 lr_schedule {lr_schedule!r}; expected 'bs32_step' or 'dop_legacy'")


class FSGPTWarmupCosineLR(LRScheduler):
    """Linear epoch warmup followed by smooth cosine annealing down to eta_min."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 5,
        total_epochs: int = 40,
        eta_min: float = 1e-5,
        warmup_start_factor: float = 0.05,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_epochs = int(warmup_epochs)
        self.total_epochs = int(total_epochs)
        self.eta_min = float(eta_min)
        self.warmup_start_factor = float(warmup_start_factor)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.warmup_epochs > 1 and self.last_epoch < self.warmup_epochs:
            alpha = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * (
                self.last_epoch / max(1, self.warmup_epochs - 1)
            )
            return [base_lr * alpha for base_lr in self.base_lrs]
        decay_span = max(1, self.total_epochs - max(1, self.warmup_epochs))
        progress = min(
            1.0,
            max(0, self.last_epoch - max(0, self.warmup_epochs - 1)) / decay_span,
        )
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * cos_factor
            for base_lr in self.base_lrs
        ]


class FSGPTDivergenceGuardCallback(BasicTSCallback):
    """Abort training early if validation metric turns non-finite or diverges."""

    training_independent = True

    def __init__(
        self,
        spike_factor: float = 2.0,
        spike_patience: int = 3,
        degrade_factor: float = 1.35,
        degrade_patience: int = 8,
        min_epochs: int = 10,
    ) -> None:
        self.spike_factor = float(spike_factor)
        self.spike_patience = int(spike_patience)
        self.degrade_factor = float(degrade_factor)
        self.degrade_patience = int(degrade_patience)
        self.min_epochs = int(min_epochs)
        self._best_val: Optional[float] = None
        self._spike_streak: int = 0
        self._degrade_streak: int = 0

    def on_train_start(self, runner: "BasicTSRunner", *args, **kwargs) -> None:
        self._best_val = None
        self._spike_streak = 0
        self._degrade_streak = 0
        runner.diverged_abort = False
        runner.divergence_reason = None

    def on_validate_end(
        self,
        runner: "BasicTSRunner",
        train_step: Optional[int] = None,
        train_epoch: Optional[int] = None,
        **kwargs,
    ) -> None:
        val_key = f"val/{runner.target_metric}"
        try:
            val_metric = float(runner.meter_pool.get_value(val_key))
        except (KeyError, ValueError, TypeError):
            return

        prev_best = getattr(runner, "best_metrics", {}).get(val_key)
        if prev_best is not None and math.isfinite(float(prev_best)):
            if self._best_val is None or float(prev_best) < self._best_val:
                self._best_val = float(prev_best)

        if not math.isfinite(val_metric):
            reason = f"non-finite {val_key}={val_metric} at epoch {train_epoch}"
            runner.logger.error("[DivergenceGuard] %s; aborting training.", reason)
            runner.should_training_stop = True
            runner.diverged_abort = True
            runner.divergence_reason = reason
            return

        if self._best_val is None or val_metric < self._best_val:
            self._best_val = val_metric
            self._spike_streak = 0
            self._degrade_streak = 0
            return

        cur_ep = int(train_epoch or 0)
        if cur_ep < self.min_epochs:
            return

        if val_metric > self._best_val * self.spike_factor:
            self._spike_streak += 1
        else:
            self._spike_streak = 0

        if val_metric > self._best_val * self.degrade_factor:
            self._degrade_streak += 1
        else:
            self._degrade_streak = 0

        if self._spike_streak >= self.spike_patience:
            reason = (
                f"{val_key}={val_metric:.4f} exceeded {self.spike_factor:.2f}x best "
                f"({self._best_val:.4f}) for {self._spike_streak} consecutive epochs (epoch {cur_ep})"
            )
            runner.logger.error("[DivergenceGuard] %s; aborting training.", reason)
            runner.should_training_stop = True
            runner.diverged_abort = True
            runner.divergence_reason = reason
        elif self._degrade_streak >= self.degrade_patience:
            reason = (
                f"{val_key}={val_metric:.4f} exceeded {self.degrade_factor:.2f}x best "
                f"({self._best_val:.4f}) for {self._degrade_streak} consecutive epochs (epoch {cur_ep})"
            )
            runner.logger.error("[DivergenceGuard] %s; aborting training.", reason)
            runner.should_training_stop = True
            runner.diverged_abort = True
            runner.divergence_reason = reason


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.npy")
    try:
        with tmp.open("wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


class FSGPTCachedForecastDataset(BasicTSDataset):
    """Dataset returning short 12-step inputs, offline K-replica H_P'' [N, 96], y_prior, and weekly prior."""

    def __init__(
        self,
        dataset_name: str,
        input_len: int = 12,
        output_len: int = 12,
        long_seq_len: int = 2016,
        hidden_dim: int = 96,
        cache_dir: Optional[str] = None,
        mode: Union[BasicTSMode, str] = "train",
        data_file_path: Optional[str] = None,
        valid_num: Optional[int] = None,
        test_num: Optional[int] = None,
        max_samples: Optional[int] = None,
        max_train_samples: Optional[int] = None,
        max_eval_samples: Optional[int] = None,
        memmap: bool = False,
        preload_cache: bool = False,
        load_prior: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(dataset_name, mode, memmap)
        self.mode_str = _normalize_mode(mode)
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.long_seq_len = int(long_seq_len)
        self.hidden_dim = int(hidden_dim)
        self.load_prior = bool(load_prior)

        full_flow, full_ts = _load_contiguous_v1_series(dataset_name, data_file_path)
        splits, train_cutoff = _build_dop_window_indices(
            total_steps=len(full_flow),
            history_seq_len=self.input_len,
            future_seq_len=self.output_len,
            dataset_name=dataset_name,
            valid_num=valid_num,
            test_num=test_num,
        )
        self._full_flow = full_flow
        self._full_ts = full_ts
        self._train_slice = full_flow[:train_cutoff].astype(np.float64)
        self.train_scaler_cutoff = train_cutoff
        self._zero_periodic = np.zeros((self.output_len, full_flow.shape[1]), dtype=np.float32)
        self._zero_hidden = np.zeros((full_flow.shape[1], self.hidden_dim), dtype=np.float32)

        indices = splits[self.mode_str]
        limit = max_train_samples if self.mode_str == "train" else max_eval_samples
        if limit is None:
            limit = max_samples
        if limit is not None and limit > 0:
            if self.mode_str == "train" and len(indices) > 2050:
                n_early = min(4, limit)
                n_late = max(0, limit - n_early)
                indices = indices[:n_early] + indices[2050 : 2050 + n_late]
            else:
                indices = indices[:limit]
        self.indices = indices

        self._cached_hidden = None
        self._cached_prior = None
        if cache_dir:
            npy_path = Path(cache_dir) / f"{self.mode_str}_h_last.npy"
            if not npy_path.is_file():
                raise FileNotFoundError(f"Missing cached feature file: {npy_path}")
            arr = np.load(npy_path, mmap_mode=None if preload_cache else "r")
            if arr.ndim == 4:
                if arr.shape[1] != len(self.indices):
                    raise ValueError(
                        f"Cached multi-replica length mismatch at {npy_path}: got {arr.shape[1]}, expected {len(self.indices)}"
                    )
            elif len(arr) != len(self.indices):
                raise ValueError(
                    f"Cached feature length mismatch at {npy_path}: got {len(arr)}, expected {len(self.indices)}"
                )
            self._cached_hidden = arr
            if self.load_prior:
                prior_path = Path(cache_dir) / f"{self.mode_str}_y_prior.npy"
                if not prior_path.is_file():
                    raise FileNotFoundError(f"Missing cached prior file: {prior_path}")
                p_arr = np.load(prior_path, mmap_mode=None if preload_cache else "r")
                if p_arr.ndim == 4:
                    if p_arr.shape[1] != len(self.indices):
                        raise ValueError(
                            f"Cached multi-replica prior length mismatch at {prior_path}: got {p_arr.shape[1]}, expected {len(self.indices)}"
                        )
                elif len(p_arr) != len(self.indices):
                    raise ValueError(
                        f"Cached prior length mismatch at {prior_path}: got {len(p_arr)}, expected {len(self.indices)}"
                    )
                self._cached_prior = p_arr

    def __getitem__(self, index: int) -> dict:
        s0, s1, s2 = self.indices[index]
        if s1 - self.long_seq_len < 0:
            periodic_flow = self._zero_periodic
            long_valid = np.bool_(False)
        else:
            p_start = s1 - self.long_seq_len
            periodic_flow = self._full_flow[p_start : p_start + self.output_len]
            long_valid = np.bool_(True)
        rep_idx = 0
        if self._cached_hidden is None:
            cached_h = self._zero_hidden
        elif self._cached_hidden.ndim == 4:
            k_rep = self._cached_hidden.shape[0]
            rep_idx = int(torch.randint(0, k_rep, (1,)).item()) if self.mode_str == "train" else 0
            cached_h = np.array(self._cached_hidden[rep_idx, index], dtype=np.float32)
        else:
            cached_h = np.array(self._cached_hidden[index], dtype=np.float32)
        item = {
            "inputs": self._full_flow[s0:s1],
            "inputs_timestamps": self._full_ts[s0:s1],
            "cached_hidden": cached_h,
            "periodic_flow": periodic_flow,
            "long_inputs_valid": long_valid,
            "targets": self._full_flow[s1:s2],
        }
        if self._cached_prior is not None:
            if self._cached_prior.ndim == 4:
                p_rep = rep_idx if rep_idx < self._cached_prior.shape[0] else 0
                item["his_prior"] = np.array(self._cached_prior[p_rep, index], dtype=np.float32)
            else:
                item["his_prior"] = np.array(self._cached_prior[index], dtype=np.float32)
        elif self.load_prior:
            item["his_prior"] = self._zero_periodic
        return item

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def data(self) -> np.ndarray:
        return self._train_slice


class FSGPTCachedForecastTaskFlow(BasicTSTaskFlow):
    """TaskFlow normalizing short inputs and masked weekly periodic flow in z-score space."""

    def preprocess(self, runner: "BasicTSRunner", data: Dict[str, Any]) -> Dict[str, Any]:
        if runner.scaler is not None:
            data["inputs"] = runner.scaler.transform(data["inputs"])
            data["targets"] = runner.scaler.transform(data["targets"])
            long_valid = data.get("long_inputs_valid", None)
            if long_valid is not None:
                valid_mask = long_valid.bool().view(-1, 1, 1)
                peri_norm = runner.scaler.transform(data["periodic_flow"])
                data["periodic_flow"] = torch.where(
                    valid_mask, peri_norm, torch.zeros_like(peri_norm)
                )
            else:
                data["periodic_flow"] = runner.scaler.transform(data["periodic_flow"])
        if "cached_hidden" in data:
            data["cached_hidden"] = data["cached_hidden"].float()
        if "his_prior" in data:
            data["his_prior"] = data["his_prior"].float()
        return data

    def postprocess(
        self, runner: "BasicTSRunner", forward_return: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not forward_return.get("_dop_rescaled", False):
            if runner.cfg.rescale and runner.scaler is not None:
                forward_return["prediction"] = runner.scaler.inverse_transform(
                    forward_return["prediction"]
                )
                forward_return["targets"] = runner.scaler.inverse_transform(
                    forward_return["targets"]
                )
            forward_return["targets_mask"] = _dop_null_mask(
                forward_return["targets"], runner.cfg.null_val
            )
            forward_return["_dop_rescaled"] = True
        return forward_return

    def get_weight(self, forward_return: Dict[str, Any]) -> float:
        return float(forward_return["targets_mask"].sum().item())


class FSGPTOnlineForecastDataset(BasicTSDataset):
    """Dataset for online frozen FSG-PT Stage-1 + GraphWaveNet Stage-2."""

    def __init__(
        self,
        dataset_name: str,
        input_len: int = 12,
        output_len: int = 12,
        long_seq_len: int = 2016,
        used_length: Optional[int] = None,
        hidden_dim: int = 96,
        eval_cache_dir: Optional[str] = None,
        preload_eval_cache: bool = True,
        load_prior: bool = True,
        mode: Union[BasicTSMode, str] = "train",
        data_file_path: Optional[str] = None,
        valid_num: Optional[int] = None,
        test_num: Optional[int] = None,
        max_samples: Optional[int] = None,
        max_train_samples: Optional[int] = None,
        max_eval_samples: Optional[int] = None,
        memmap: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(dataset_name, mode, memmap)
        self.mode_str = _normalize_mode(mode)
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.long_seq_len = int(long_seq_len)
        self.used_length = int(used_length or self.long_seq_len)
        self.hidden_dim = int(hidden_dim)
        self.load_prior = bool(load_prior)

        full_flow, full_ts = _load_contiguous_v1_series(dataset_name, data_file_path)
        splits, train_cutoff = _build_dop_window_indices(
            total_steps=len(full_flow),
            history_seq_len=self.input_len,
            future_seq_len=self.output_len,
            dataset_name=dataset_name,
            valid_num=valid_num,
            test_num=test_num,
        )
        self._full_flow = full_flow
        self._full_ts = full_ts
        self._train_slice = full_flow[:train_cutoff].astype(np.float64)
        self.train_scaler_cutoff = train_cutoff
        self._zero_periodic = np.zeros((self.output_len, full_flow.shape[1]), dtype=np.float32)
        self._zero_long_tail = np.zeros((self.used_length, full_flow.shape[1]), dtype=np.float32)
        self._zero_long_ts_tail = np.zeros((self.used_length, 2), dtype=np.float32)

        indices = splits[self.mode_str]
        limit = max_train_samples if self.mode_str == "train" else max_eval_samples
        if limit is None:
            limit = max_samples
        if limit is not None and limit > 0:
            if self.mode_str == "train" and len(indices) > 2050:
                n_early = min(4, limit)
                n_late = max(0, limit - n_early)
                indices = indices[:n_early] + indices[2050 : 2050 + n_late]
            else:
                indices = indices[:limit]
        self.indices = indices

        self._eval_cached_hidden = None
        self._eval_cached_prior = None
        if eval_cache_dir and self.mode_str in ("val", "test"):
            npy_path = Path(eval_cache_dir) / f"{self.mode_str}_h_last.npy"
            if not npy_path.is_file():
                raise FileNotFoundError(f"Missing eval cached feature file: {npy_path}")
            arr = np.load(npy_path, mmap_mode=None if preload_eval_cache else "r")
            if len(arr) != len(self.indices):
                raise ValueError(
                    f"Eval cached feature length mismatch at {npy_path}: got {len(arr)}, expected {len(self.indices)}"
                )
            self._eval_cached_hidden = arr
            if self.load_prior:
                prior_path = Path(eval_cache_dir) / f"{self.mode_str}_y_prior.npy"
                if prior_path.is_file():
                    p_arr = np.load(prior_path, mmap_mode=None if preload_eval_cache else "r")
                    if len(p_arr) != len(self.indices):
                        raise ValueError(
                            f"Eval cached prior length mismatch at {prior_path}: got {len(p_arr)}, expected {len(self.indices)}"
                        )
                    self._eval_cached_prior = p_arr

    def __getitem__(self, index: int) -> dict:
        s0, s1, s2 = self.indices[index]
        if s1 - self.long_seq_len < 0:
            periodic_flow = self._zero_periodic
            long_valid = np.bool_(False)
        else:
            p_start = s1 - self.long_seq_len
            periodic_flow = self._full_flow[p_start : p_start + self.output_len]
            long_valid = np.bool_(True)

        item: Dict[str, Any] = {
            "inputs": self._full_flow[s0:s1],
            "inputs_timestamps": self._full_ts[s0:s1],
            "periodic_flow": periodic_flow,
            "long_inputs_valid": long_valid,
            "targets": self._full_flow[s1:s2],
        }
        if self._eval_cached_hidden is not None:
            item["cached_hidden"] = np.array(self._eval_cached_hidden[index], dtype=np.float32)
            if self._eval_cached_prior is not None:
                item["his_prior"] = np.array(self._eval_cached_prior[index], dtype=np.float32)
        else:
            if long_valid:
                item["long_inputs"] = self._full_flow[s1 - self.used_length : s1]
                item["long_inputs_timestamps"] = self._full_ts[s1 - self.used_length : s1]
            else:
                item["long_inputs"] = self._zero_long_tail
                item["long_inputs_timestamps"] = self._zero_long_ts_tail
        return item

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def data(self) -> np.ndarray:
        return self._train_slice


class FSGPTOnlineForecastTaskFlow(BasicTSTaskFlow):
    """TaskFlow normalizing short inputs, masked periodic flow, and optional online long_inputs."""

    def preprocess(self, runner: "BasicTSRunner", data: Dict[str, Any]) -> Dict[str, Any]:
        if runner.scaler is not None:
            data["inputs"] = runner.scaler.transform(data["inputs"])
            data["targets"] = runner.scaler.transform(data["targets"])
            long_valid = data.get("long_inputs_valid", None)
            valid_mask = long_valid.bool().view(-1, 1, 1) if long_valid is not None else None
            if "periodic_flow" in data:
                peri_norm = runner.scaler.transform(data["periodic_flow"])
                data["periodic_flow"] = (
                    torch.where(valid_mask, peri_norm, torch.zeros_like(peri_norm))
                    if valid_mask is not None
                    else peri_norm
                )
            if "long_inputs" in data:
                long_norm = runner.scaler.transform(data["long_inputs"])
                data["long_inputs"] = (
                    torch.where(valid_mask, long_norm, torch.zeros_like(long_norm))
                    if valid_mask is not None
                    else long_norm
                )
        if "cached_hidden" in data:
            data["cached_hidden"] = data["cached_hidden"].float()
        if "his_prior" in data:
            data["his_prior"] = data["his_prior"].float()
        return data

    def postprocess(
        self, runner: "BasicTSRunner", forward_return: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not forward_return.get("_dop_rescaled", False):
            if runner.cfg.rescale and runner.scaler is not None:
                forward_return["prediction"] = runner.scaler.inverse_transform(
                    forward_return["prediction"]
                )
                forward_return["targets"] = runner.scaler.inverse_transform(
                    forward_return["targets"]
                )
            forward_return["targets_mask"] = _dop_null_mask(
                forward_return["targets"], runner.cfg.null_val
            )
            forward_return["_dop_rescaled"] = True
        return forward_return

    def get_weight(self, forward_return: Dict[str, Any]) -> float:
        return float(forward_return["targets_mask"].sum().item())


def extract_fsgpt_stage1_cache(
    *,
    dataset_name: str,
    pretrain_ckpt: str,
    cache_dir: Union[str, Path],
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    dropout: float = 0.1,
    used_length: int = 2016,
    num_spa_layers: int = 3,
    head_dropout: float = 0.1,
    mask_unsupervised_last_anchor: bool = True,
    allow_cross_city_load: bool = False,
    train_cache_replicas: int = 8,
    save_prior: bool = True,
    use_bf16: Optional[bool] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    save_dtype: str = "float16",
    splits: Tuple[str, ...] = ("train", "val", "test"),
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract frozen Stage-1 H_P'' [N, out_dim] and optional predictor(H_P'') [12, N] into cache_dir."""
    if dataset_name not in FSGPT_DATASET_PRESETS:
        raise KeyError(f"Unknown FSG-PT dataset preset: {dataset_name}")
    preset = FSGPT_DATASET_PRESETS[dataset_name]
    eff_used_len = int(used_length)
    out_dir = Path(cache_dir).resolve()
    ckpt_resolved = str(Path(pretrain_ckpt).resolve())
    meta_path = out_dir / "cache_meta.json"
    req_splits = tuple(splits)
    k_train = max(1, int(train_cache_replicas))
    need_prior = bool(save_prior)
    eff_bf16 = (k_train > 1) if use_bf16 is None else bool(use_bf16)

    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prior_ok = (not need_prior) or (
                bool(meta.get("save_prior", False))
                and all((out_dir / f"{sp}_y_prior.npy").is_file() for sp in req_splits)
            )
            if (
                meta.get("model_id") == MODEL_ID
                and meta.get("model_version") == MODEL_VERSION
                and meta.get("pretrain_ckpt") == ckpt_resolved
                and meta.get("dataset_name") == dataset_name
                and meta.get("save_dtype") == save_dtype
                and bool(meta.get("use_bf16", False)) == bool(eff_bf16 and torch.cuda.is_available())
                and int(meta.get("train_cache_replicas", 1)) == k_train
                and int(meta.get("used_length", 2016)) == eff_used_len
                and int(meta.get("num_spa_layers", 3)) == int(num_spa_layers)
                and bool(meta.get("mask_unsupervised_last_anchor", True)) == bool(mask_unsupervised_last_anchor)
                and bool(meta.get("allow_cross_city_load", False)) == bool(allow_cross_city_load)
                and all((out_dir / f"{sp}_h_last.npy").is_file() for sp in req_splits)
                and prior_ok
            ):
                return meta
        except (OSError, json.JSONDecodeError):
            pass

    num_nodes = preset["num_nodes"]
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    use_bf16_cuda = bool(eff_bf16 and dev.type == "cuda")
    if batch_size is None:
        if eff_used_len >= 2016 and num_nodes > 500:
            batch_size = 4 if use_bf16_cuda else 2
        elif eff_used_len >= 2016 and num_nodes > 250:
            batch_size = 8
        else:
            batch_size = 16 if (k_train > 1 and use_bf16_cuda) else 8

    m_cfg = FSGPTPretrainConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        dropout=dropout,
        used_length=eff_used_len,
        use_bf16=use_bf16_cuda,
        num_spa_layers=int(num_spa_layers),
        head_dropout=float(head_dropout),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
    )
    model = FSGPTPretrainForForecasting(m_cfg).to(dev)
    load_info = load_fsgpt_stage1_state_dict(
        model.core,
        ckpt_resolved,
        allow_cross_city=bool(allow_cross_city_load),
    )
    model.eval()

    train_ref = DoPForecastDataset(
        dataset_name=dataset_name,
        mode="train",
        data_file_path=dataset_dir,
        max_train_samples=max_train_samples,
    )
    scaler = DoPGlobalZScoreScaler()
    scaler.fit(train_ref.data)
    np_dtype = np.float16 if save_dtype == "float16" else np.float32

    def _run_split_pass(ds_obj: DoPForecastDataset, stochastic_train: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if stochastic_train:
            model.train()
        else:
            model.eval()
        zero_flow = torch.zeros(1, eff_used_len, num_nodes, device=dev, dtype=torch.float32)
        zero_ts = torch.zeros(1, eff_used_len, 2, device=dev, dtype=torch.float32)
        if need_prior:
            hz_t, pz_t = model.encode_last_patch_with_prior(zero_flow, zero_ts)
            h_zero_np = hz_t.squeeze(0).cpu().numpy().astype(np_dtype)
            p_zero_np = pz_t.squeeze(0).cpu().numpy().astype(np_dtype)
        else:
            h_zero_np = model.encode_last_patch(zero_flow, zero_ts).squeeze(0).cpu().numpy().astype(np_dtype)
            p_zero_np = None
        ld = DataLoader(ds_obj, batch_size=batch_size, shuffle=False, num_workers=0)
        arr = np.empty((len(ds_obj), num_nodes, out_dim), dtype=np_dtype)
        prior_arr = np.empty((len(ds_obj), 12, num_nodes), dtype=np_dtype) if need_prior else None
        pos = 0
        for batch in ld:
            bs_cur = batch["inputs"].shape[0]
            valid = batch["long_inputs_valid"].numpy()
            if valid.all():
                long_u = scaler.transform(batch["long_inputs"][:, -eff_used_len:, :].to(dev))
                long_ts = batch["long_inputs_timestamps"][:, -eff_used_len:, :].to(dev)
                if need_prior:
                    f_t, p_t = model.encode_last_patch_with_prior(long_u, long_ts)
                    arr[pos : pos + bs_cur] = f_t.cpu().numpy().astype(np_dtype)
                    prior_arr[pos : pos + bs_cur] = p_t.cpu().numpy().astype(np_dtype)
                else:
                    feats = model.encode_last_patch(long_u, long_ts).cpu().numpy().astype(np_dtype)
                    arr[pos : pos + bs_cur] = feats
            elif (~valid).all():
                arr[pos : pos + bs_cur] = h_zero_np[None, :, :]
                if prior_arr is not None:
                    prior_arr[pos : pos + bs_cur] = p_zero_np[None, :, :]
            else:
                valid_idx = np.nonzero(valid)[0]
                arr[pos : pos + bs_cur] = h_zero_np[None, :, :]
                if prior_arr is not None:
                    prior_arr[pos : pos + bs_cur] = p_zero_np[None, :, :]
                v_t = torch.as_tensor(valid_idx, dtype=torch.long)
                long_u = scaler.transform(batch["long_inputs"][v_t, -eff_used_len:, :].to(dev))
                long_ts = batch["long_inputs_timestamps"][v_t, -eff_used_len:, :].to(dev)
                if need_prior:
                    f_t, p_t = model.encode_last_patch_with_prior(long_u, long_ts)
                    arr[pos + valid_idx] = f_t.cpu().numpy().astype(np_dtype)
                    prior_arr[pos + valid_idx] = p_t.cpu().numpy().astype(np_dtype)
                else:
                    feats_v = model.encode_last_patch(long_u, long_ts).cpu().numpy().astype(np_dtype)
                    arr[pos + valid_idx] = feats_v
            pos += bs_cur
        return arr, prior_arr

    t0 = time.perf_counter()
    with torch.no_grad():
        split_counts: Dict[str, int] = {}
        for split in req_splits:
            ds = DoPForecastDataset(
                dataset_name=dataset_name,
                mode=split,
                data_file_path=dataset_dir,
                max_train_samples=max_train_samples,
                max_eval_samples=max_eval_samples,
            )
            if split == "train" and k_train > 1:
                out_arr = np.empty((k_train, len(ds), num_nodes, out_dim), dtype=np_dtype)
                out_prior = np.empty((k_train, len(ds), 12, num_nodes), dtype=np_dtype) if need_prior else None
                for rep_i in range(k_train):
                    torch.manual_seed(42 + rep_i)
                    if dev.type == "cuda":
                        torch.cuda.manual_seed_all(42 + rep_i)
                    a_i, p_i = _run_split_pass(ds, stochastic_train=True)
                    out_arr[rep_i] = a_i
                    if out_prior is not None:
                        out_prior[rep_i] = p_i
                model.eval()
            else:
                out_arr, out_prior = _run_split_pass(ds, stochastic_train=False)
            _atomic_save_npy(out_dir / f"{split}_h_last.npy", out_arr)
            if out_prior is not None:
                _atomic_save_npy(out_dir / f"{split}_y_prior.npy", out_prior)
            split_counts[split] = len(ds)

    extract_sec = round(time.perf_counter() - t0, 2)
    meta = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "dataset_name": dataset_name,
        "pretrain_ckpt": ckpt_resolved,
        "d_model": d_model,
        "out_dim": out_dim,
        "lev": lev,
        "used_length": eff_used_len,
        "num_spa_layers": int(num_spa_layers),
        "mask_unsupervised_last_anchor": bool(mask_unsupervised_last_anchor),
        "allow_cross_city_load": bool(allow_cross_city_load),
        "load_info": load_info,
        "train_cache_replicas": k_train,
        "save_prior": need_prior,
        "use_bf16": use_bf16_cuda,
        "save_dtype": save_dtype,
        "splits": list(req_splits),
        "split_counts": split_counts,
        "scaler_stats": {k: float(v) for k, v in scaler.stats.items()},
        "extract_sec": extract_sec,
        "cache_dir": str(out_dir),
    }
    _atomic_write_json(meta_path, meta)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def build_fsgpt_pretrain_config(
    *,
    dataset_name: str,
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    dropout: float = 0.1,
    used_length: int = 2016,
    use_bf16: bool = True,
    anchors: Optional[Tuple[int, ...]] = None,
    num_spa_layers: int = 3,
    head_dropout: float = 0.1,
    rep_reg_weight: float = 0.5,
    tail_loss_weight: float = 2.5,
    tail_steps: int = 288,
    mask_unsupervised_last_anchor: bool = True,
    train_stride: int = 1,
    val_stride: int = 1,
    num_epochs: int = 40,
    batch_size: Optional[int] = None,
    seed: int = 42,
    gpus: Optional[str] = "0",
    ckpt_save_dir: Optional[str] = None,
    eval_every_epoch: bool = False,
    save_results: bool = False,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    extra_callbacks: Optional[List[BasicTSCallback]] = None,
) -> BasicTSForecastingConfig:
    """Build BasicTS v1 Stage-1 pretraining config for FSG-PT v1.0.0."""
    if dataset_name not in FSGPT_DATASET_PRESETS:
        raise KeyError(f"Unknown FSG-PT dataset preset: {dataset_name}")
    validate_coprime_stride(train_stride, steps_per_day=288, name="train_stride", check_week=True)
    validate_coprime_stride(val_stride, steps_per_day=288, name="val_stride", check_week=True)
    preset = FSGPT_DATASET_PRESETS[dataset_name]
    bs = preset["pretrain_batch_size"] if batch_size is None else int(batch_size)

    model_cfg = FSGPTPretrainConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        dropout=dropout,
        used_length=int(used_length),
        use_bf16=bool(use_bf16),
        anchors=anchors,
        num_spa_layers=int(num_spa_layers),
        head_dropout=float(head_dropout),
        rep_reg_weight=float(rep_reg_weight),
        tail_loss_weight=float(tail_loss_weight),
        tail_steps=int(tail_steps),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
    )
    use_fsgpt_loss = float(rep_reg_weight) > 0.0 or float(tail_loss_weight) > 1.0
    callbacks: List[BasicTSCallback] = [
        DoPRescaleBeforeLossCallback(),
        GradientClipping(max_norm=5.0),
        FSGPTDivergenceGuardCallback(),
    ]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    ds_params: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "input_len": 2016,
        "output_len": 12,
        "data_file_path": dataset_dir,
    }
    if int(train_stride) > 1:
        ds_params["stride"] = int(train_stride)
    if int(val_stride) > 1:
        ds_params["val_stride"] = int(val_stride)
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    effective_warmup = min(5, max(1, int(num_epochs) // 4)) if int(num_epochs) >= 8 else 1
    return BasicTSForecastingConfig(
        model=FSGPTPretrainForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=DoPPretrainDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=DoPPretrainTaskFlow(),
        loss=fsgpt_pretrain_loss if use_fsgpt_loss else dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=int(num_epochs),
        optimizer=AdamW,
        optimizer_params={"lr": 0.001, "weight_decay": 1.0e-4, "eps": 1.0e-8, "betas": (0.9, 0.98)},
        lr_scheduler=FSGPTWarmupCosineLR,
        lr_scheduler_params={
            "warmup_epochs": effective_warmup,
            "total_epochs": int(num_epochs),
            "eta_min": 1.0e-5,
            "warmup_start_factor": 0.05,
        },
        callbacks=callbacks,
        train_batch_size=bs,
        val_batch_size=bs,
        test_batch_size=bs,
        train_data_shuffle=True,
        val_data_shuffle=False,
        test_data_shuffle=False,
        train_data_num_workers=0,
        val_data_num_workers=0,
        test_data_num_workers=0,
        train_data_pin_memory=True,
        val_data_pin_memory=True,
        test_data_pin_memory=True,
        val_interval=1,
        test_interval=1 if eval_every_epoch else max(int(num_epochs) + 1, 10**6),
        eval_after_train=True,
        eval_checkpoint="best",
        save_results=save_results,
        ckpt_save_dir=ckpt_save_dir,
        seed=seed,
        gpus=gpus,
        cudnn_enabled=True,
    )


def build_fsgpt_cached_forecast_config(
    *,
    dataset_name: str,
    cache_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    hidden_dim: int = 96,
    hidden_feature_dropout: float = 0.0,
    hidden_modality_dropout: float = 0.0,
    hidden_noise_std: float = 0.0,
    hidden_mult_noise_std: float = 0.0,
    use_conflict_gate: bool = True,
    conflict_aug_prob: float = 0.15,
    conflict_aug_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3),
    lr_schedule: str = "bs32_step",
    preload_cache: bool = True,
    num_workers: int = 2,
    num_epochs: int = 200,
    batch_size: Optional[int] = 32,
    seed: int = 42,
    gpus: Optional[str] = "0",
    ckpt_save_dir: Optional[str] = None,
    eval_every_epoch: bool = False,
    save_results: bool = True,
    save_result_fields: Optional[List[str]] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    extra_callbacks: Optional[List[BasicTSCallback]] = None,
) -> BasicTSForecastingConfig:
    """Build BasicTS v1 Stage-2 cached-feature GraphWaveNet config for FSG-PT v1.0.0."""
    if dataset_name not in FSGPT_DATASET_PRESETS:
        raise KeyError(f"Unknown FSG-PT dataset preset: {dataset_name}")
    preset = FSGPT_DATASET_PRESETS[dataset_name]
    bs = preset["forecast_batch_size"] if batch_size is None else int(batch_size)
    effective_fields = list(save_result_fields) if save_result_fields is not None else ["prediction"]
    sched_cls, sched_params = _resolve_stage2_lr_scheduler(lr_schedule)

    model_cfg = FSGPTCachedForecastConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        num_nodes=preset["num_nodes"],
        hidden_dim=hidden_dim,
        hidden_feature_dropout=float(hidden_feature_dropout),
        hidden_modality_dropout=float(hidden_modality_dropout),
        hidden_noise_std=float(hidden_noise_std),
        hidden_mult_noise_std=float(hidden_mult_noise_std),
        use_conflict_gate=bool(use_conflict_gate),
        conflict_aug_prob=float(conflict_aug_prob),
        conflict_aug_mix=tuple(float(x) for x in conflict_aug_mix),
    )
    callbacks: List[BasicTSCallback] = [
        DoPRescaleBeforeLossCallback(),
        CurriculumLearning(prediction_length=12, warm_up_epochs=0, cl_epochs=6, step_size=1),
        GradientClipping(max_norm=3.0),
    ]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    ds_params: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "input_len": 12,
        "output_len": 12,
        "long_seq_len": 2016,
        "hidden_dim": hidden_dim,
        "cache_dir": str(Path(cache_dir).resolve()) if cache_dir else None,
        "data_file_path": dataset_dir,
        "load_prior": bool(use_conflict_gate),
    }
    if preload_cache:
        ds_params["preload_cache"] = True
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=FSGPTCachedForecastForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=FSGPTCachedForecastDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=FSGPTCachedForecastTaskFlow(),
        loss=dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=int(num_epochs),
        optimizer=Adam,
        optimizer_params={
            "lr": 0.002,
            "weight_decay": 1.0e-5,
            "eps": 1.0e-8,
        },
        lr_scheduler=sched_cls,
        lr_scheduler_params=sched_params,
        callbacks=callbacks,
        train_batch_size=bs,
        val_batch_size=bs,
        test_batch_size=bs,
        train_data_shuffle=True,
        val_data_shuffle=False,
        test_data_shuffle=False,
        train_data_num_workers=int(num_workers),
        val_data_num_workers=0,
        test_data_num_workers=0,
        train_data_pin_memory=True,
        val_data_pin_memory=True,
        test_data_pin_memory=True,
        val_interval=1,
        test_interval=1 if eval_every_epoch else max(int(num_epochs) + 1, 10**6),
        eval_horizons=list(range(1, 13)),
        eval_after_train=True,
        eval_checkpoint="best",
        save_results=save_results,
        save_result_fields=effective_fields,
        ckpt_save_dir=ckpt_save_dir,
        ddp_find_unused_parameters=True,
        seed=seed,
        gpus=gpus,
        cudnn_enabled=True,
    )


def build_fsgpt_online_forecast_config(
    *,
    dataset_name: str,
    pretrain_ckpt: str,
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    pretrain_dropout: float = 0.1,
    used_length: int = 2016,
    use_bf16: bool = True,
    anchors: Optional[Tuple[int, ...]] = None,
    num_spa_layers: int = 3,
    head_dropout: float = 0.1,
    mask_unsupervised_last_anchor: bool = True,
    allow_cross_city_load: bool = False,
    freeze_pretrain_eval: bool = False,
    hidden_feature_dropout: float = 0.0,
    hidden_modality_dropout: float = 0.0,
    hidden_noise_std: float = 0.0,
    hidden_mult_noise_std: float = 0.0,
    use_conflict_gate: bool = True,
    conflict_aug_prob: float = 0.15,
    conflict_aug_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3),
    lr_schedule: str = "bs32_step",
    eval_cache_dir: Optional[str] = None,
    preload_eval_cache: bool = True,
    num_workers: int = 0,
    num_epochs: int = 200,
    batch_size: Optional[int] = 32,
    seed: int = 42,
    gpus: Optional[str] = "0",
    ckpt_save_dir: Optional[str] = None,
    eval_every_epoch: bool = False,
    save_results: bool = True,
    save_result_fields: Optional[List[str]] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    extra_callbacks: Optional[List[BasicTSCallback]] = None,
) -> BasicTSForecastingConfig:
    """Build BasicTS v1 Stage-2 online frozen-encoder GraphWaveNet config for FSG-PT v1.0.0."""
    if dataset_name not in FSGPT_DATASET_PRESETS:
        raise KeyError(f"Unknown FSG-PT dataset preset: {dataset_name}")
    preset = FSGPT_DATASET_PRESETS[dataset_name]
    bs = preset["forecast_batch_size"] if batch_size is None else int(batch_size)
    effective_fields = list(save_result_fields) if save_result_fields is not None else ["prediction"]
    sched_cls, sched_params = _resolve_stage2_lr_scheduler(lr_schedule)

    model_cfg = FSGPTOnlineForecastConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        num_nodes=preset["num_nodes"],
        pre_trained_path=str(Path(pretrain_ckpt).resolve()) if pretrain_ckpt else "",
        allow_cross_city_load=bool(allow_cross_city_load),
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        pretrain_dropout=float(pretrain_dropout),
        used_length=int(used_length),
        use_bf16=bool(use_bf16),
        anchors=anchors,
        num_spa_layers=int(num_spa_layers),
        head_dropout=float(head_dropout),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
        freeze_pretrain_eval=bool(freeze_pretrain_eval),
        hidden_feature_dropout=float(hidden_feature_dropout),
        hidden_modality_dropout=float(hidden_modality_dropout),
        hidden_noise_std=float(hidden_noise_std),
        hidden_mult_noise_std=float(hidden_mult_noise_std),
        use_conflict_gate=bool(use_conflict_gate),
        conflict_aug_prob=float(conflict_aug_prob),
        conflict_aug_mix=tuple(float(x) for x in conflict_aug_mix),
    )
    callbacks: List[BasicTSCallback] = [
        DoPRescaleBeforeLossCallback(),
        CurriculumLearning(prediction_length=12, warm_up_epochs=0, cl_epochs=6, step_size=1),
        GradientClipping(max_norm=3.0),
    ]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    ds_params: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "input_len": 12,
        "output_len": 12,
        "long_seq_len": 2016,
        "used_length": int(used_length),
        "hidden_dim": out_dim,
        "eval_cache_dir": str(Path(eval_cache_dir).resolve()) if eval_cache_dir else None,
        "preload_eval_cache": bool(preload_eval_cache),
        "load_prior": bool(use_conflict_gate),
        "data_file_path": dataset_dir,
    }
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=FSGPTOnlineForecastForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=FSGPTOnlineForecastDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=FSGPTOnlineForecastTaskFlow(),
        loss=dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=int(num_epochs),
        optimizer=Adam,
        optimizer_params={
            "lr": 0.002,
            "weight_decay": 1.0e-5,
            "eps": 1.0e-8,
        },
        lr_scheduler=sched_cls,
        lr_scheduler_params=sched_params,
        callbacks=callbacks,
        train_batch_size=bs,
        val_batch_size=bs,
        test_batch_size=bs,
        train_data_shuffle=True,
        val_data_shuffle=False,
        test_data_shuffle=False,
        train_data_num_workers=int(num_workers),
        val_data_num_workers=0 if eval_cache_dir else int(num_workers),
        test_data_num_workers=0 if eval_cache_dir else int(num_workers),
        train_data_pin_memory=True,
        val_data_pin_memory=True,
        test_data_pin_memory=True,
        val_interval=1,
        test_interval=1 if eval_every_epoch else max(int(num_epochs) + 1, 10**6),
        eval_horizons=list(range(1, 13)),
        eval_after_train=True,
        eval_checkpoint="best",
        save_results=save_results,
        save_result_fields=effective_fields,
        ckpt_save_dir=ckpt_save_dir,
        ddp_find_unused_parameters=True,
        seed=seed,
        gpus=gpus,
        cudnn_enabled=True,
    )


__all__ = [
    "EXIT_DIVERGED",
    "FSGPTCachedForecastDataset",
    "FSGPTCachedForecastTaskFlow",
    "FSGPTDivergenceGuardCallback",
    "FSGPTOnlineForecastDataset",
    "FSGPTOnlineForecastTaskFlow",
    "FSGPTWarmupCosineLR",
    "FSGPT_DATASET_PRESETS",
    "build_fsgpt_cached_forecast_config",
    "build_fsgpt_online_forecast_config",
    "build_fsgpt_pretrain_config",
    "extract_fsgpt_stage1_cache",
    "fsgpt_pretrain_loss",
    "validate_coprime_stride",
]
