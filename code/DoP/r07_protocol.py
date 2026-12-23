"""Route-07 training/evaluation taskflows, offline feature cache extractor, and config builders."""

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
from basicts.runners.callback import (
    BasicTSCallback,
    CurriculumLearning,
    GradientClipping,
)
from basicts.runners.taskflow import BasicTSTaskFlow
from basicts.utils.constants import BasicTSMode

from .arch.core import _strip_pretrain_state_dict_prefixes
from .arch.r07_arch import (
    R07CachedForecastForForecasting,
    R07OnlineForecastForForecasting,
    R07PretrainForForecasting,
)
from .config.dop_config import DOP_DATASET_PRESETS
from .config.r07_config import (
    R07CachedForecastConfig,
    R07OnlineForecastConfig,
    R07PretrainConfig,
)
from .data import (
    DoPForecastDataset,
    DoPGlobalZScoreScaler,
    DoPPretrainDataset,
    _build_dop_window_indices,
    _load_contiguous_v1_series,
    _normalize_mode,
)
from .protocol import (
    DoPForecastTaskFlow,
    DoPPretrainTaskFlow,
    DoPRescaleBeforeLossCallback,
    _dop_null_mask,
    dop_masked_mae,
    dop_masked_mape,
    dop_masked_rmse,
)

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner

R07_SPECTRAL_ARCHS = (
    "r7c_spa_framelet",
    "r7c_v3_spa_framelet",
    "r7e_hybrid_pyramid_spa",
    "r7a_csf_pyramid",
)
R07_ALL_STAGE1_ARCHS = (*R07_SPECTRAL_ARCHS, "dop_opt")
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


def r07_pretrain_loss(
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
    key = str(lr_schedule or "dop_legacy").lower()
    if key == "dop_legacy":
        return MultiStepLR, {"milestones": [1, 18, 36, 54, 72], "gamma": 0.5}
    if key == "bs32_step":
        # Matches bs=8 step budget at 1e-3 through the 66ep CL phase, then decays cleanly across Ep 75-200
        return MultiStepLR, {"milestones": [1, 75, 115, 150, 175], "gamma": 0.5}
    raise ValueError(f"Unknown Stage-2 lr_schedule {lr_schedule!r}; expected 'dop_legacy' or 'bs32_step'")


class R07WarmupCosineLR(LRScheduler):
    """Linear epoch warmup followed by smooth cosine annealing down to eta_min."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 5,
        total_epochs: int = 150,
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


class R07DivergenceGuardCallback(BasicTSCallback):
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


class R07CachedForecastDataset(BasicTSDataset):
    """Dataset returning short 12-step inputs, offline cached H_P'' [N, 96], and weekly periodic flow."""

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
        load_prior: bool = False,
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


class R07CachedForecastTaskFlow(BasicTSTaskFlow):
    """TaskFlow matching DoPForecastTaskFlow for cached H_P'' + masked periodic normalization."""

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


class R07OnlineForecastDataset(BasicTSDataset):
    """Exact-parity accelerated dataset for online frozen Stage-1 + GraphWaveNet Stage-2.

    - In train mode: slices only the tail `used_length` steps plus 12-step `periodic_flow`
      (eliminating dead middle-step bandwidth waste while staying bit-identical to DoPForecastDataset).
    - In val/test mode when `eval_cache_dir` is provided: loads deterministic precomputed `.eval()`
      `{mode}_h_last.npy` directly into RAM and skips slicing `long_inputs` altogether.
    """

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
        preset = DOP_DATASET_PRESETS.get(dataset_name, {})
        self.used_length = int(used_length or preset.get("used_length", self.long_seq_len))
        self.hidden_dim = int(hidden_dim)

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


class R07OnlineForecastTaskFlow(BasicTSTaskFlow):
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


def extract_stage1_feature_cache(
    *,
    arch_name: str,
    dataset_name: str,
    pretrain_ckpt: str,
    cache_dir: Union[str, Path],
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    dropout: float = 0.1,
    used_length: Optional[int] = None,
    num_spa_layers: int = 2,
    use_regime_gate: bool = False,
    head_dropout: float = 0.0,
    mask_unsupervised_last_anchor: bool = False,
    train_cache_replicas: int = 1,
    save_prior: bool = False,
    use_bf16: Optional[bool] = None,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    save_dtype: str = "float16",
    splits: Tuple[str, ...] = ("train", "val", "test"),
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract frozen Stage-1 H_P'' [N, out_dim] (and optional predictor(H_P'') [12, N]) into cache_dir."""
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    preset = DOP_DATASET_PRESETS[dataset_name]
    eff_used_len = int(preset["used_length"] if used_length is None else used_length)
    out_dir = Path(cache_dir).resolve()
    ckpt_resolved = str(Path(pretrain_ckpt).resolve())
    meta_path = out_dir / "cache_meta.json"
    req_splits = tuple(splits)
    k_train = max(1, int(train_cache_replicas))
    need_prior = bool(save_prior)

    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prior_ok = (not need_prior) or (
                bool(meta.get("save_prior", False))
                and all((out_dir / f"{sp}_y_prior.npy").is_file() for sp in req_splits)
            )
            if (
                meta.get("pretrain_ckpt") == ckpt_resolved
                and meta.get("arch_name") == arch_name
                and meta.get("dataset_name") == dataset_name
                and meta.get("save_dtype") == save_dtype
                and bool(meta.get("use_bf16", False)) == bool(use_bf16)
                and int(meta.get("train_cache_replicas", 1)) == k_train
                and int(meta.get("used_length", preset["used_length"])) == eff_used_len
                and int(meta.get("num_spa_layers", 2)) == int(num_spa_layers)
                and bool(meta.get("use_regime_gate", False)) == bool(use_regime_gate)
                and bool(meta.get("mask_unsupervised_last_anchor", False)) == bool(mask_unsupervised_last_anchor)
                and all((out_dir / f"{sp}_h_last.npy").is_file() for sp in req_splits)
                and prior_ok
            ):
                return meta
        except (OSError, json.JSONDecodeError):
            pass

    if use_bf16 is None:
        use_bf16 = k_train > 1
    num_nodes = preset["num_nodes"]
    used_len = eff_used_len
    if batch_size is None:
        if used_len >= 2016 and num_nodes > 500:
            batch_size = 4 if use_bf16 else 2
        elif used_len >= 2016 and num_nodes > 250:
            batch_size = 8
        else:
            batch_size = 16 if (k_train > 1 and use_bf16) else 8

    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    m_cfg = R07PretrainConfig(
        arch_name=arch_name,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        dropout=dropout,
        used_length=eff_used_len,
        use_bf16=bool(use_bf16 and dev.type == "cuda"),
        num_spa_layers=int(num_spa_layers),
        use_regime_gate=bool(use_regime_gate),
        head_dropout=float(head_dropout),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
    )
    model = R07PretrainForForecasting(m_cfg).to(dev)
    ckpt_dict = torch.load(ckpt_resolved, map_location="cpu")
    raw_sd = ckpt_dict.get("model_state_dict", ckpt_dict)
    cleaned_sd = _strip_pretrain_state_dict_prefixes(raw_sd)
    try:
        model.core.load_state_dict(cleaned_sd, strict=True)
    except RuntimeError:
        model.load_state_dict(raw_sd, strict=True)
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
        zero_flow = torch.zeros(1, used_len, num_nodes, device=dev, dtype=torch.float32)
        zero_ts = torch.zeros(1, used_len, 2, device=dev, dtype=torch.float32)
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
                long_u = scaler.transform(batch["long_inputs"][:, -used_len:, :].to(dev))
                long_ts = batch["long_inputs_timestamps"][:, -used_len:, :].to(dev)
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
                long_u = scaler.transform(batch["long_inputs"][v_t, -used_len:, :].to(dev))
                long_ts = batch["long_inputs_timestamps"][v_t, -used_len:, :].to(dev)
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
        "arch_name": arch_name,
        "dataset_name": dataset_name,
        "pretrain_ckpt": ckpt_resolved,
        "d_model": d_model,
        "out_dim": out_dim,
        "lev": lev,
        "used_length": eff_used_len,
        "num_spa_layers": int(num_spa_layers),
        "use_regime_gate": bool(use_regime_gate),
        "mask_unsupervised_last_anchor": bool(mask_unsupervised_last_anchor),
        "train_cache_replicas": k_train,
        "save_prior": need_prior,
        "use_bf16": bool(use_bf16 and dev.type == "cuda"),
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


def build_r07_pretrain_config(
    *,
    arch_name: str,
    dataset_name: str,
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    dropout: float = 0.1,
    used_length: Optional[int] = None,
    use_bf16: Optional[bool] = None,
    anchors: Optional[Tuple[int, ...]] = None,
    target_lags: Optional[Tuple[int, ...]] = None,
    num_spa_layers: int = 2,
    use_regime_gate: bool = False,
    head_dropout: float = 0.0,
    rep_reg_weight: float = 0.0,
    tail_loss_weight: float = 1.0,
    tail_steps: int = 288,
    mask_unsupervised_last_anchor: bool = False,
    train_stride: int = 1,
    val_stride: int = 1,
    num_epochs: int = 150,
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
    """Build BasicTS v1 Stage-1 config for R7C / R7C-v3 / R7E / R7A or DoP_Opt."""
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    validate_coprime_stride(train_stride, steps_per_day=288, name="train_stride", check_week=True)
    validate_coprime_stride(val_stride, steps_per_day=288, name="val_stride", check_week=True)
    preset = DOP_DATASET_PRESETS[dataset_name]
    eff_used_len = int(preset["used_length"] if used_length is None else used_length)
    bs = preset["pretrain_batch_size"] if batch_size is None else int(batch_size)
    arch_l = str(arch_name).lower()
    if use_bf16 is None:
        use_bf16 = arch_l != "dop_opt"

    model_cfg = R07PretrainConfig(
        arch_name=arch_l,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        dropout=dropout,
        used_length=eff_used_len,
        use_bf16=bool(use_bf16),
        anchors=anchors,
        target_lags=target_lags,
        num_spa_layers=int(num_spa_layers),
        use_regime_gate=bool(use_regime_gate),
        head_dropout=float(head_dropout),
        rep_reg_weight=float(rep_reg_weight),
        tail_loss_weight=float(tail_loss_weight),
        tail_steps=int(tail_steps),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
    )
    use_r07_loss = float(rep_reg_weight) > 0.0 or float(tail_loss_weight) > 1.0
    callbacks: List[BasicTSCallback] = [
        DoPRescaleBeforeLossCallback(),
        GradientClipping(max_norm=5.0),
        R07DivergenceGuardCallback(),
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

    if arch_l == "dop_opt":
        opt_cls = Adam
        opt_params = {"lr": 0.001, "weight_decay": 0.0, "eps": 1.0e-8, "betas": (0.9, 0.95)}
        sched_cls = MultiStepLR
        sched_params = {"milestones": [50], "gamma": 0.5}
    else:
        opt_cls = AdamW
        opt_params = {"lr": 0.001, "weight_decay": 1.0e-4, "eps": 1.0e-8, "betas": (0.9, 0.98)}
        effective_warmup = min(5, max(1, int(num_epochs) // 4)) if int(num_epochs) >= 8 else 1
        sched_cls = R07WarmupCosineLR
        sched_params = {
            "warmup_epochs": effective_warmup,
            "total_epochs": int(num_epochs),
            "eta_min": 1.0e-5,
            "warmup_start_factor": 0.05,
        }

    return BasicTSForecastingConfig(
        model=R07PretrainForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=DoPPretrainDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=DoPPretrainTaskFlow(),
        loss=r07_pretrain_loss if use_r07_loss else dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=int(num_epochs),
        optimizer=opt_cls,
        optimizer_params=opt_params,
        lr_scheduler=sched_cls,
        lr_scheduler_params=sched_params,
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


def build_r07_cached_forecast_config(
    *,
    dataset_name: str,
    cache_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    hidden_dim: int = 96,
    hidden_feature_dropout: float = 0.0,
    hidden_modality_dropout: float = 0.0,
    hidden_noise_std: float = 0.0,
    hidden_mult_noise_std: float = 0.0,
    use_conflict_gate: bool = False,
    conflict_aug_prob: float = 0.0,
    conflict_gate_mode: str = "legacy",
    lr_schedule: str = "dop_legacy",
    preload_cache: bool = False,
    num_workers: int = 0,
    num_epochs: int = 200,
    batch_size: Optional[int] = None,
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
    """Build verbatim DoP GraphWaveNet Stage-2 config consuming offline-cached H_P''."""
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    preset = DOP_DATASET_PRESETS[dataset_name]
    bs = preset["forecast_batch_size"] if batch_size is None else int(batch_size)
    effective_fields = list(save_result_fields) if save_result_fields is not None else ["prediction"]
    sched_cls, sched_params = _resolve_stage2_lr_scheduler(lr_schedule)

    model_cfg = R07CachedForecastConfig(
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
        conflict_gate_mode=str(conflict_gate_mode or "legacy"),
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
    }
    if preload_cache:
        ds_params["preload_cache"] = True
    if use_conflict_gate:
        ds_params["load_prior"] = True
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=R07CachedForecastForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=R07CachedForecastDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=R07CachedForecastTaskFlow(),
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


def build_r07_online_forecast_config(
    *,
    arch_name: str,
    dataset_name: str,
    pretrain_ckpt: str,
    dataset_dir: Optional[str] = None,
    d_model: int = 96,
    out_dim: int = 96,
    lev: int = 1,
    pretrain_dropout: float = 0.1,
    used_length: Optional[int] = None,
    use_bf16: Optional[bool] = None,
    anchors: Optional[Tuple[int, ...]] = None,
    target_lags: Optional[Tuple[int, ...]] = None,
    num_spa_layers: int = 2,
    use_regime_gate: bool = False,
    head_dropout: float = 0.0,
    mask_unsupervised_last_anchor: bool = False,
    freeze_pretrain_eval: bool = False,
    hidden_feature_dropout: float = 0.0,
    hidden_modality_dropout: float = 0.0,
    hidden_noise_std: float = 0.0,
    hidden_mult_noise_std: float = 0.0,
    lr_schedule: str = "dop_legacy",
    eval_cache_dir: Optional[str] = None,
    preload_eval_cache: bool = True,
    num_workers: int = 0,
    num_epochs: int = 200,
    batch_size: Optional[int] = None,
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
    """Build verbatim DoP GraphWaveNet Stage-2 config running frozen R07 Stage-1 online.

    Uses R07OnlineForecastDataset + R07OnlineForecastTaskFlow for bit-exact acceleration:
    - Training slices only tail `used_length` + 12-step `periodic_flow` (with optional num_workers).
    - Val/test optionally reuse deterministic `.eval()` static cache (`eval_cache_dir`) with zero error.
    """
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    preset = DOP_DATASET_PRESETS[dataset_name]
    eff_used_len = int(preset["used_length"] if used_length is None else used_length)
    bs = preset["forecast_batch_size"] if batch_size is None else int(batch_size)
    arch_l = str(arch_name).lower()
    if use_bf16 is None:
        use_bf16 = arch_l != "dop_opt"
    effective_fields = list(save_result_fields) if save_result_fields is not None else ["prediction"]
    sched_cls, sched_params = _resolve_stage2_lr_scheduler(lr_schedule)

    model_cfg = R07OnlineForecastConfig(
        arch_name=arch_l,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        num_nodes=preset["num_nodes"],
        pre_trained_path=str(Path(pretrain_ckpt).resolve()) if pretrain_ckpt else "",
        d_model=d_model,
        out_dim=out_dim,
        lev=lev,
        pretrain_dropout=float(pretrain_dropout),
        used_length=eff_used_len,
        use_bf16=bool(use_bf16),
        anchors=anchors,
        target_lags=target_lags,
        num_spa_layers=int(num_spa_layers),
        use_regime_gate=bool(use_regime_gate),
        head_dropout=float(head_dropout),
        mask_unsupervised_last_anchor=bool(mask_unsupervised_last_anchor),
        freeze_pretrain_eval=bool(freeze_pretrain_eval),
        hidden_feature_dropout=float(hidden_feature_dropout),
        hidden_modality_dropout=float(hidden_modality_dropout),
        hidden_noise_std=float(hidden_noise_std),
        hidden_mult_noise_std=float(hidden_mult_noise_std),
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
        "used_length": eff_used_len,
        "hidden_dim": out_dim,
        "eval_cache_dir": str(Path(eval_cache_dir).resolve()) if eval_cache_dir else None,
        "preload_eval_cache": bool(preload_eval_cache),
        "data_file_path": dataset_dir,
    }
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=R07OnlineForecastForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=R07OnlineForecastDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=R07OnlineForecastTaskFlow(),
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
    "R07CachedForecastDataset",
    "R07CachedForecastTaskFlow",
    "R07DivergenceGuardCallback",
    "R07OnlineForecastDataset",
    "R07OnlineForecastTaskFlow",
    "R07WarmupCosineLR",
    "R07_ALL_STAGE1_ARCHS",
    "R07_SPECTRAL_ARCHS",
    "build_r07_cached_forecast_config",
    "build_r07_online_forecast_config",
    "build_r07_pretrain_config",
    "extract_stage1_feature_cache",
    "r07_pretrain_loss",
]
