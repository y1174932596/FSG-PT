"""DoP training/evaluation taskflows, rescaling callback, metrics, and config builders."""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR

from basicts.configs import BasicTSForecastingConfig
from basicts.runners.callback import (
    BasicTSCallback,
    CurriculumLearning,
    GradientClipping,
)
from basicts.runners.taskflow import BasicTSTaskFlow

from .arch.dop_arch import DoPForecastForForecasting, DoPPretrainForForecasting
from .config.dop_config import (
    DOP_DATASET_PRESETS,
    DoPForecastConfig,
    DoPPretrainConfig,
)
from .data import DoPForecastDataset, DoPGlobalZScoreScaler, DoPPretrainDataset

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner


def _dop_null_mask(labels: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Bit-exact replica of DoP/basicts/metrics/{mae,rmse,mape}.py masking (<1e-4 -> 0)."""
    clean_labels = torch.where(labels < 1e-4, torch.zeros_like(labels), labels)
    if np.isnan(null_val):
        return ~torch.isnan(clean_labels)
    return clean_labels != null_val


def dop_masked_mae(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    targets_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact replica of DoP/basicts/metrics/mae.py:masked_mae (null_val=0.0)."""
    clean_targets = torch.where(targets < 1e-4, torch.zeros_like(targets), targets)
    mask = (clean_targets != 0.0) if targets_mask is None else targets_mask
    mask = mask.float()
    mask = mask / torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(prediction - clean_targets) * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def dop_masked_rmse(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    targets_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact replica of DoP/basicts/metrics/rmse.py:masked_rmse (null_val=0.0)."""
    clean_targets = torch.where(targets < 1e-4, torch.zeros_like(targets), targets)
    mask = (clean_targets != 0.0) if targets_mask is None else targets_mask
    mask = mask.float()
    mask = mask / torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = (prediction - clean_targets) ** 2 * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.sqrt(torch.mean(loss))


def dop_masked_mape(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    targets_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact replica of DoP/basicts/metrics/mape.py:masked_mape (null_val=0.0)."""
    clean_targets = torch.where(targets < 1e-4, torch.zeros_like(targets), targets)
    mask = (clean_targets != 0.0) if targets_mask is None else targets_mask
    mask = mask.float()
    mask = mask / torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(prediction - clean_targets) / clean_targets
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


class DoPPretrainTaskFlow(BasicTSTaskFlow):
    """Preprocess & postprocess for DoP Stage-1 pretraining (all inputs normalized, no zero overwrite)."""

    def preprocess(self, runner: "BasicTSRunner", data: Dict[str, Any]) -> Dict[str, Any]:
        if runner.scaler is not None:
            data["inputs"] = runner.scaler.transform(data["inputs"])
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


class DoPForecastTaskFlow(BasicTSTaskFlow):
    """Preprocess & postprocess for DoP Stage-2 forecasting (short + valid-masked long normalization)."""

    def preprocess(self, runner: "BasicTSRunner", data: Dict[str, Any]) -> Dict[str, Any]:
        if runner.scaler is not None:
            data["inputs"] = runner.scaler.transform(data["inputs"])
            data["targets"] = runner.scaler.transform(data["targets"])
            long_valid = data.get("long_inputs_valid", None)
            if long_valid is not None:
                valid_mask = long_valid.bool().view(-1, 1, 1)
                long_norm = runner.scaler.transform(data["long_inputs"])
                data["long_inputs"] = torch.where(
                    valid_mask, long_norm, torch.zeros_like(long_norm)
                )
            else:
                data["long_inputs"] = runner.scaler.transform(data["long_inputs"])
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


class DoPRescaleBeforeLossCallback(BasicTSCallback):
    """Rescale prediction and targets BEFORE loss & CurriculumLearning (matches DoP BaseTSFRunner)."""

    def on_compute_loss(self, runner: "BasicTSRunner", **kwargs) -> None:
        forward_return = kwargs["forward_return"]
        if forward_return.get("_dop_rescaled", False):
            return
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


def evaluate_dop_global(
    prediction: np.ndarray,
    targets: np.ndarray,
    horizons: Optional[List[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute exact global MAE/RMSE/MAPE over full concatenated arrays (matches DoP test())."""
    pred_t = torch.from_numpy(np.asarray(prediction, dtype=np.float32))
    true_t = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    out: Dict[str, Dict[str, float]] = {
        "overall": {
            "MAE": float(dop_masked_mae(pred_t, true_t).item()),
            "RMSE": float(dop_masked_rmse(pred_t, true_t).item()),
            "MAPE": float(dop_masked_mape(pred_t, true_t).item()),
        }
    }
    if horizons:
        for h in horizons:
            idx = h - 1
            out[f"horizon_{h}"] = {
                "MAE": float(dop_masked_mae(pred_t[:, idx, :], true_t[:, idx, :]).item()),
                "RMSE": float(dop_masked_rmse(pred_t[:, idx, :], true_t[:, idx, :]).item()),
                "MAPE": float(dop_masked_mape(pred_t[:, idx, :], true_t[:, idx, :]).item()),
            }
    return out


def build_dop_pretrain_config(
    dataset_name: str,
    *,
    dataset_dir: Optional[str] = None,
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
    """Build BasicTS v1 config for DoP Stage-1 pretraining matching upstream hyperparams."""
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    preset = DOP_DATASET_PRESETS[dataset_name]
    bs = preset["pretrain_batch_size"] if batch_size is None else int(batch_size)

    model_cfg = DoPPretrainConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        used_length=preset["used_length"],
    )
    callbacks: List[BasicTSCallback] = [
        DoPRescaleBeforeLossCallback(),
        GradientClipping(max_norm=5.0),
    ]
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    ds_params: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "input_len": 2016,
        "output_len": 12,
        "data_file_path": dataset_dir,
    }
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=DoPPretrainForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=DoPPretrainDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=DoPPretrainTaskFlow(),
        loss=dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=num_epochs,
        optimizer=Adam,
        optimizer_params={
            "lr": 0.001,
            "weight_decay": 0.0,
            "eps": 1.0e-8,
            "betas": (0.9, 0.95),
        },
        lr_scheduler=MultiStepLR,
        lr_scheduler_params={"milestones": [50], "gamma": 0.5},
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
        test_interval=1 if eval_every_epoch else max(num_epochs + 1, 10**6),
        eval_after_train=True,
        eval_checkpoint="best",
        save_results=save_results,
        ckpt_save_dir=ckpt_save_dir,
        seed=seed,
        gpus=gpus,
        cudnn_enabled=True,
    )


def build_dop_forecast_config(
    dataset_name: str,
    pre_trained_path: str,
    *,
    dataset_dir: Optional[str] = None,
    num_epochs: int = 200,
    batch_size: Optional[int] = None,
    seed: int = 42,
    gpus: Optional[str] = "0",
    ckpt_save_dir: Optional[str] = None,
    eval_every_epoch: bool = False,
    save_results: bool = True,
    freeze_pretrain_eval: bool = False,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    extra_callbacks: Optional[List[BasicTSCallback]] = None,
) -> BasicTSForecastingConfig:
    """Build BasicTS v1 config for DoP Stage-2 forecasting matching upstream hyperparams."""
    if dataset_name not in DOP_DATASET_PRESETS:
        raise KeyError(f"Unknown DoP dataset preset: {dataset_name}")
    preset = DOP_DATASET_PRESETS[dataset_name]
    bs = preset["forecast_batch_size"] if batch_size is None else int(batch_size)

    model_cfg = DoPForecastConfig(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        num_nodes=preset["num_nodes"],
        used_length=preset["used_length"],
        pre_trained_path=pre_trained_path,
        freeze_pretrain_eval=freeze_pretrain_eval,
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
        "data_file_path": dataset_dir,
    }
    if max_train_samples is not None:
        ds_params["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        ds_params["max_eval_samples"] = max_eval_samples

    return BasicTSForecastingConfig(
        model=DoPForecastForForecasting,
        model_config=model_cfg,
        dataset_name=dataset_name,
        dataset_type=DoPForecastDataset,
        dataset_params=ds_params,
        scaler=DoPGlobalZScoreScaler,
        norm_each_channel=False,
        rescale=True,
        null_val=0.0,
        taskflow=DoPForecastTaskFlow(),
        loss=dop_masked_mae,
        metrics=[
            ("MAE", dop_masked_mae),
            ("RMSE", dop_masked_rmse),
            ("MAPE", dop_masked_mape),
        ],
        target_metric="MAE",
        best_metric="min",
        num_epochs=num_epochs,
        optimizer=Adam,
        optimizer_params={
            "lr": 0.002,
            "weight_decay": 1.0e-5,
            "eps": 1.0e-8,
        },
        lr_scheduler=MultiStepLR,
        lr_scheduler_params={"milestones": [1, 18, 36, 54, 72], "gamma": 0.5},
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
        test_interval=1 if eval_every_epoch else max(num_epochs + 1, 10**6),
        eval_horizons=list(range(1, 13)),
        eval_after_train=True,
        eval_checkpoint="best",
        save_results=save_results,
        ckpt_save_dir=ckpt_save_dir,
        ddp_find_unused_parameters=True,
        seed=seed,
        gpus=gpus,
        cudnn_enabled=True,
    )


__all__ = [
    "DoPForecastTaskFlow",
    "DoPPretrainTaskFlow",
    "DoPRescaleBeforeLossCallback",
    "build_dop_forecast_config",
    "build_dop_pretrain_config",
    "dop_masked_mae",
    "dop_masked_mape",
    "dop_masked_rmse",
    "evaluate_dop_global",
]
