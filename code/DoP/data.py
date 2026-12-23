"""Zero-copy BasicTS v1 datasets, adjacency loader, and global float64 Z-score scaler for DoP.

Reads directly from read-only datasets/basicts_v1/<dataset>/ ({train,val,test}_{data,timestamps}.npy
and adj_mx.pkl), reconstructs the exact full contiguous series, and reproduces DoP's exact
cross-boundary window indices, scaler cutoff, integer day-of-week encoding, and <seq_len zero mask.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from basicts.data.base_dataset import BasicTSDataset
from basicts.scaler.base_scaler import BasicTSScaler
from basicts.utils.adjacent_matrix_norm import (
    calculate_scaled_laplacian,
    calculate_symmetric_message_passing_adj,
    calculate_symmetric_normalized_laplacian,
    calculate_transition_matrix,
)
from basicts.utils.constants import BasicTSMode
from basicts.utils.serialization import load_pkl

# Exact hardcoded valid/test window counts from hikvision-research/DoP
# scripts/data_preparation/PEMS0*/generate_training_data.py
DOP_SPLIT_COUNTS: Dict[str, Tuple[int, int]] = {
    "PEMS03": (5237, 5237),
    "PEMS04": (3394, 3394),
    "PEMS07": (5640, 5640),
    "PEMS08": (3566, 3566),
}


def _resolve_dataset_dir(dataset_name: str, data_file_path: Optional[str]) -> Path:
    if data_file_path:
        return Path(data_file_path)
    return Path("datasets") / dataset_name


def load_dop_adj(
    dataset_name: str,
    adj_type: str = "original",
    dataset_dir: Optional[str] = None,
):
    """Load adjacency matrix matching DoP/basicts/utils/serialization.py:load_adj."""
    base_dir = _resolve_dataset_dir(dataset_name, dataset_dir)
    file_path = base_dir / "adj_mx.pkl"
    try:
        _, _, adj_mx = load_pkl(str(file_path))
    except ValueError:
        adj_mx = load_pkl(str(file_path))

    if adj_type == "scalap":
        adj = [calculate_scaled_laplacian(adj_mx).astype(np.float32).todense()]
    elif adj_type == "normlap":
        adj = [calculate_symmetric_normalized_laplacian(adj_mx).astype(np.float32).todense()]
    elif adj_type == "symnadj":
        adj = [calculate_symmetric_message_passing_adj(adj_mx).astype(np.float32).todense()]
    elif adj_type == "transition":
        adj = [calculate_transition_matrix(adj_mx).T]
    elif adj_type == "doubletransition":
        adj = [calculate_transition_matrix(adj_mx).T, calculate_transition_matrix(adj_mx.T).T]
    elif adj_type == "identity":
        adj = [np.diag(np.ones(adj_mx.shape[0])).astype(np.float32)]
    elif adj_type == "original":
        adj = adj_mx
    else:
        raise ValueError(f"Undefined adjacency matrix type: {adj_type}")
    return adj, adj_mx


def _load_contiguous_v1_series(
    dataset_name: str, data_file_path: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate basicts_v1 train/val/test .npy into full [T, N] flow and [T, 2] timestamps."""
    base_dir = _resolve_dataset_dir(dataset_name, data_file_path)
    flows = [np.load(base_dir / f"{split}_data.npy") for split in ("train", "val", "test")]
    ts_list = [
        np.load(base_dir / f"{split}_timestamps.npy") for split in ("train", "val", "test")
    ]
    full_flow = np.concatenate(flows, axis=0).astype(np.float32, copy=False)
    full_ts = np.concatenate(ts_list, axis=0).astype(np.float32, copy=False)
    # basicts_v1 stores [tod in [0,1), dow/7]; DoP expects [tod in [0,1), dow in {0..6}]
    tod = full_ts[:, 0:1]
    dow = np.rint(full_ts[:, 1:2] * 7.0).astype(np.float32)
    dop_ts = np.concatenate([tod, dow], axis=-1)
    return full_flow, dop_ts


def _build_dop_window_indices(
    total_steps: int,
    history_seq_len: int,
    future_seq_len: int,
    dataset_name: str,
    valid_num: Optional[int] = None,
    test_num: Optional[int] = None,
    train_ratio: float = 0.6,
    valid_ratio: float = 0.2,
) -> Tuple[Dict[str, List[Tuple[int, int, int]]], int]:
    """Replicate DoP generate_training_data.py window list and scaler cutoff."""
    num_samples = total_steps - (history_seq_len + future_seq_len) + 1
    if valid_num is None or test_num is None:
        if dataset_name in DOP_SPLIT_COUNTS:
            v_cnt, t_cnt = DOP_SPLIT_COUNTS[dataset_name]
        else:
            short_samples = total_steps - (12 + future_seq_len) + 1
            v_cnt = round(short_samples * valid_ratio)
            t_cnt = short_samples - round(short_samples * train_ratio) - v_cnt
        valid_num = v_cnt if valid_num is None else valid_num
        test_num = t_cnt if test_num is None else test_num

    train_num = num_samples - valid_num - test_num
    if train_num <= 0:
        raise ValueError(
            f"Invalid DoP split: total={total_steps}, history={history_seq_len}, "
            f"future={future_seq_len}, valid={valid_num}, test={test_num}"
        )

    index_list = [
        (t - history_seq_len, t, t + future_seq_len)
        for t in range(history_seq_len, num_samples + history_seq_len)
    ]
    splits = {
        "train": index_list[:train_num],
        "val": index_list[train_num : train_num + valid_num],
        "test": index_list[train_num + valid_num : train_num + valid_num + test_num],
    }
    train_scaler_cutoff = splits["train"][-1][1]
    return splits, train_scaler_cutoff


def _normalize_mode(mode: Union[BasicTSMode, str]) -> str:
    mode_str = mode.value if isinstance(mode, BasicTSMode) else str(mode)
    if mode_str == "valid":
        return "val"
    if mode_str not in ("train", "val", "test"):
        raise ValueError(f"Unsupported mode: {mode}")
    return mode_str


class DoPGlobalZScoreScaler(BasicTSScaler):
    """Bit-exact replica of DoP standard_transform / re_standard_transform (float64 stats)."""

    def __init__(self, norm_each_channel: bool = False, rescale: bool = True, stats: dict = None):
        super().__init__(norm_each_channel=False, rescale=rescale, stats=stats or {})

    def fit(self, data: Union[np.ndarray, torch.Tensor]) -> None:
        if self.stats:
            return
        if isinstance(data, np.ndarray):
            arr = data.astype(np.float64, copy=False)
            mean = float(arr.mean())
            std = float(arr.std())
        else:
            arr = data.detach().cpu().double()
            mean = float(arr.mean().item())
            std = float(arr.std(unbiased=False).item())
        if std == 0.0:
            std = 1.0
        self.stats["mean"] = mean
        self.stats["std"] = std

    def transform(self, input_data: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mean = float(self.stats["mean"])
        std = float(self.stats["std"])
        # Match upstream: compute (data_f64 - mean) / std in float64 then cast to float32
        normed = ((input_data.double() - mean) / std).to(dtype=input_data.dtype)
        if mask is not None:
            normed = torch.where(mask, normed, input_data)
        return normed

    def inverse_transform(
        self, input_data: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mean = float(self.stats["mean"])
        std = float(self.stats["std"])
        # Match upstream re_standard_transform: data = data * std; data = data + mean
        denormed = input_data * std
        denormed = denormed + mean
        if mask is not None:
            denormed = torch.where(mask, denormed, input_data)
        return denormed


class DoPPretrainDataset(BasicTSDataset):
    """Zero-copy BasicTS v1 dataset for DoP Stage-1 pretraining (in2016_out12)."""

    def __init__(
        self,
        dataset_name: str,
        input_len: int = 2016,
        output_len: int = 12,
        mode: Union[BasicTSMode, str] = "train",
        data_file_path: Optional[str] = None,
        valid_num: Optional[int] = None,
        test_num: Optional[int] = None,
        max_samples: Optional[int] = None,
        max_train_samples: Optional[int] = None,
        max_eval_samples: Optional[int] = None,
        stride: int = 1,
        val_stride: int = 1,
        memmap: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(dataset_name, mode, memmap)
        self.mode_str = _normalize_mode(mode)
        self.input_len = int(input_len)
        self.output_len = int(output_len)
        self.stride = max(1, int(stride))
        self.val_stride = max(1, int(val_stride))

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
        indices = splits[self.mode_str]
        if self.mode_str == "train" and self.stride > 1:
            indices = indices[:: self.stride]
        elif self.mode_str == "val" and self.val_stride > 1:
            indices = indices[:: self.val_stride]
        limit = (
            max_train_samples if self.mode_str == "train" else max_eval_samples
        )
        if limit is None:
            limit = max_samples
        if limit is not None and limit > 0:
            indices = indices[:limit]
        self.indices = indices

    def __getitem__(self, index: int) -> dict:
        s0, s1, s2 = self.indices[index]
        return {
            "inputs": self._full_flow[s0:s1],
            "inputs_timestamps": self._full_ts[s0:s1],
            "targets": self._full_flow[s1:s2],
        }

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def data(self) -> np.ndarray:
        """Return exact [:train_scaler_cutoff] float64 slice for DoPGlobalZScoreScaler.fit."""
        return self._train_slice


class DoPForecastDataset(BasicTSDataset):
    """Zero-copy BasicTS v1 dataset for DoP Stage-2 forecasting (short 12 + long 2016)."""

    def __init__(
        self,
        dataset_name: str,
        input_len: int = 12,
        output_len: int = 12,
        long_seq_len: int = 2016,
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
        self._zero_long_flow = np.zeros((self.long_seq_len, full_flow.shape[1]), dtype=np.float32)
        self._zero_long_ts = np.zeros((self.long_seq_len, 2), dtype=np.float32)

        indices = splits[self.mode_str]
        limit = (
            max_train_samples if self.mode_str == "train" else max_eval_samples
        )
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

    def __getitem__(self, index: int) -> dict:
        s0, s1, s2 = self.indices[index]
        if s1 - self.long_seq_len < 0:
            long_flow = self._zero_long_flow
            long_ts = self._zero_long_ts
            long_valid = np.bool_(False)
        else:
            long_flow = self._full_flow[s1 - self.long_seq_len : s1]
            long_ts = self._full_ts[s1 - self.long_seq_len : s1]
            long_valid = np.bool_(True)
        return {
            "inputs": self._full_flow[s0:s1],
            "inputs_timestamps": self._full_ts[s0:s1],
            "long_inputs": long_flow,
            "long_inputs_timestamps": long_ts,
            "long_inputs_valid": long_valid,
            "targets": self._full_flow[s1:s2],
        }

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def data(self) -> np.ndarray:
        """Return exact [:train_scaler_cutoff] float64 slice for DoPGlobalZScoreScaler.fit."""
        return self._train_slice
