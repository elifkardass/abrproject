from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _is_float(text):
    try:
        float(text)
        return True
    except Exception:
        return False


class ABRDataset(Dataset):
    def __init__(
        self,
        csv_path,
        time_min=0.0,
        time_max=15.0,
        use_reference_pair=False,
        reference_group_col="ear_id",
        reference_intensity_col="intensity",
        baseline_min=-1.0,
        baseline_max=0.0,
    ):
        self.csv_path = str(csv_path)
        self.df = pd.read_csv(csv_path, low_memory=False)

        self.signal_cols = [col for col in self.df.columns if _is_float(col)]
        time_axis = np.array(self.signal_cols, dtype=np.float32)

        signals = self.df[self.signal_cols].to_numpy(dtype=np.float32)

        baseline_mask = (time_axis >= baseline_min) & (time_axis <= baseline_max)
        if baseline_mask.sum() > 0:
            baseline = signals[:, baseline_mask].mean(axis=1, keepdims=True)
            signals = signals - baseline

        crop_mask = (time_axis >= time_min) & (time_axis <= time_max)
        signals = signals[:, crop_mask]
        self.time_axis = time_axis[crop_mask]

        abs_max = np.abs(signals).max(axis=1, keepdims=True)
        signals = signals / (abs_max + 1e-8)

        if use_reference_pair:
            reference_signals = self._build_reference_signals(
                df=self.df,
                signals=signals,
                group_col=reference_group_col,
                intensity_col=reference_intensity_col,
            )
            stacked_signals = np.stack([reference_signals, signals], axis=1)
            self.signals = torch.from_numpy(stacked_signals).float()
        else:
            self.signals = torch.from_numpy(signals).float().unsqueeze(1)

        self.use_reference_pair = use_reference_pair
        self.in_channels = int(self.signals.shape[1])

        self.exists = torch.from_numpy(
            self.df["wave5_exists"].to_numpy(dtype=np.float32)
        ).float()

        intensity_np = pd.to_numeric(self.df["intensity"], errors="coerce").to_numpy(dtype=np.float32)
        intensity_np = np.nan_to_num(intensity_np, nan=0.0)
        self.intensity = torch.from_numpy(intensity_np).float()

        raw_latency = self.df["accurate fifth latency"].to_numpy(dtype=np.float32)
        mask_np = (~np.isnan(raw_latency)).astype(np.float32)
        latency_np = np.where(np.isnan(raw_latency), 0.0, raw_latency).astype(np.float32)

        self.mask = torch.from_numpy(mask_np).float()
        self.latency = torch.from_numpy(latency_np).float()

    @staticmethod
    def _build_reference_signals(df, signals, group_col, intensity_col):
        if group_col not in df.columns:
            raise KeyError(f"reference group column not found: {group_col}")
        if intensity_col not in df.columns:
            raise KeyError(f"reference intensity column not found: {intensity_col}")

        intensity = pd.to_numeric(df[intensity_col], errors="coerce")
        if intensity.isna().any():
            raise ValueError(f"reference intensity column contains non-numeric values: {intensity_col}")

        if "is_augmented" in df.columns:
            original_mask = (
                pd.to_numeric(df["is_augmented"], errors="coerce").fillna(0).to_numpy() == 0
            )
        else:
            original_mask = np.ones(len(df), dtype=bool)

        reference_indices = np.zeros(len(df), dtype=np.int64)

        grouped = df.groupby(group_col, sort=False).groups
        for _, index_values in grouped.items():
            group_idx = np.asarray(list(index_values), dtype=np.int64)
            original_group_idx = group_idx[original_mask[group_idx]]
            candidate_idx = original_group_idx if len(original_group_idx) > 0 else group_idx
            candidate_intensity = intensity.iloc[candidate_idx].to_numpy(dtype=np.float32)
            ref_idx = int(candidate_idx[np.argmax(candidate_intensity)])
            reference_indices[group_idx] = ref_idx

        return signals[reference_indices]

    def __len__(self):
        return self.signals.shape[0]

    def __getitem__(self, idx):
        return {
            "signal": self.signals[idx],
            "exists": self.exists[idx],
            "latency": self.latency[idx],
            "mask": self.mask[idx],
            "intensity": self.intensity[idx],
        }


def build_datasets(data_dir, use_reference_pair=False, time_min=0.0, time_max=15.0):
    data_dir = Path(data_dir)
    train_csv = data_dir / "07_train_augmented.csv"
    val_csv = data_dir / "05_val.csv"
    test_csv = data_dir / "06_test.csv"

    train_dataset = ABRDataset(
        train_csv,
        use_reference_pair=use_reference_pair,
        time_min=time_min,
        time_max=time_max,
    )
    val_dataset = ABRDataset(
        val_csv,
        use_reference_pair=use_reference_pair,
        time_min=time_min,
        time_max=time_max,
    )
    test_dataset = ABRDataset(
        test_csv,
        use_reference_pair=use_reference_pair,
        time_min=time_min,
        time_max=time_max,
    )
    return train_dataset, val_dataset, test_dataset
