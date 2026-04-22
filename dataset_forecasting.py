import pickle
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import torch


def _compute_split_indices(total_length, seq_length, pred_length, valid_length, test_length):
    train_end = total_length - seq_length - valid_length - test_length + 1
    valid_start = total_length - seq_length - valid_length - test_length + pred_length
    valid_end = total_length - seq_length - test_length + pred_length
    test_start = total_length - seq_length - test_length + pred_length
    test_end = total_length - seq_length + pred_length
    return train_end, valid_start, valid_end, test_start, test_end


def _load_custom_daily_data(csv_path, value_col, time_col, daily_agg):
    frame = pd.read_csv(csv_path)
    if time_col not in frame.columns:
        raise ValueError(f"time column '{time_col}' not found in {csv_path}")
    if value_col not in frame.columns:
        raise ValueError(f"value column '{value_col}' not found in {csv_path}")

    frame[time_col] = pd.to_datetime(frame[time_col], errors="coerce")
    frame = frame.dropna(subset=[time_col, value_col]).sort_values(time_col)
    frame = frame[[time_col, value_col]].set_index(time_col)
    daily_series = frame[value_col].resample("D").agg(daily_agg).dropna()

    if daily_series.empty:
        raise ValueError("daily aggregated series is empty; please check csv/time column/aggregation")

    main_data = daily_series.to_numpy(dtype=np.float32).reshape(-1, 1)
    mask_data = np.ones_like(main_data, dtype=np.float32)
    return main_data, mask_data


class Forecasting_Dataset(Dataset):
    def __init__(
        self,
        mode,
        main_data,
        mask_data,
        mean_data,
        std_data,
        history_length,
        pred_length,
        valid_length,
        test_length,
    ):
        self.history_length = history_length
        self.pred_length = pred_length
        self.valid_length = valid_length
        self.test_length = test_length
        self.seq_length = self.history_length + self.pred_length

        self.mean_data = mean_data.astype(np.float32)
        self.std_data = std_data.astype(np.float32)
        self.main_data = ((main_data - self.mean_data) / self.std_data).astype(np.float32)
        self.mask_data = mask_data.astype(np.float32)

        total_length = len(self.main_data)
        train_end, valid_start, valid_end, test_start, test_end = _compute_split_indices(
            total_length, self.seq_length, self.pred_length, self.valid_length, self.test_length
        )
        if train_end <= 0:
            raise ValueError(
                "insufficient time steps for the selected history/pred/valid/test lengths"
            )

        if mode == "train":
            raw_index = np.arange(0, train_end, 1)
        elif mode == "valid":
            raw_index = np.arange(valid_start, valid_end, self.pred_length)
        elif mode == "test":
            raw_index = np.arange(test_start, test_end, self.pred_length)
        else:
            raise ValueError(f"unknown mode: {mode}")

        max_start = total_length - self.seq_length
        self.use_index = raw_index[raw_index <= max_start]
        if len(self.use_index) == 0:
            raise ValueError(
                f"no valid windows for mode={mode}; please reduce history/pred/valid/test lengths"
            )

    def __getitem__(self, orgindex):
        index = self.use_index[orgindex]
        target_mask = self.mask_data[index : index + self.seq_length].copy()
        target_mask[-self.pred_length :] = 0.0  # prediction region
        sample = {
            "observed_data": self.main_data[index : index + self.seq_length],
            "observed_mask": self.mask_data[index : index + self.seq_length],
            "gt_mask": target_mask,
            "timepoints": np.arange(self.seq_length, dtype=np.float32),
            "feature_id": np.arange(self.main_data.shape[1], dtype=np.float32),
        }
        return sample

    def __len__(self):
        return len(self.use_index)


def _prepare_data(
    datatype,
    history_length,
    pred_length,
    valid_length,
    test_length,
    csv_path=None,
    value_col="active_power_kw",
    time_col="date",
    daily_agg="mean",
):
    if datatype == "electricity":
        datafolder = "./data/electricity_nips"
        data_path = datafolder + "/data.pkl"
        with open(data_path, "rb") as f:
            main_data, mask_data = pickle.load(f)
        meanstd_path = datafolder + "/meanstd.pkl"
        with open(meanstd_path, "rb") as f:
            mean_data, std_data = pickle.load(f)
        return (
            main_data.astype(np.float32),
            mask_data.astype(np.float32),
            mean_data.astype(np.float32),
            std_data.astype(np.float32),
        )

    if datatype != "custom_csv":
        raise ValueError(f"unsupported datatype: {datatype}")
    if not csv_path:
        raise ValueError("csv_path is required when datatype='custom_csv'")

    main_data, mask_data = _load_custom_daily_data(csv_path, value_col, time_col, daily_agg)
    seq_length = history_length + pred_length
    train_end, _, _, _, _ = _compute_split_indices(
        len(main_data), seq_length, pred_length, valid_length, test_length
    )
    if train_end <= 0:
        raise ValueError(
            "insufficient daily rows for selected window lengths after split"
        )

    train_values = main_data[: train_end + seq_length - 1]
    mean_data = train_values.mean(axis=0)
    std_data = train_values.std(axis=0)
    std_data = np.where(std_data < 1e-6, 1.0, std_data)
    return main_data, mask_data, mean_data.astype(np.float32), std_data.astype(np.float32)


def get_dataloader(
    datatype,
    device,
    batch_size=8,
    history_length=168,
    pred_length=24,
    valid_length=24 * 5,
    test_length=24 * 7,
    csv_path=None,
    value_col="active_power_kw",
    time_col="date",
    daily_agg="mean",
):
    main_data, mask_data, mean_data, std_data = _prepare_data(
        datatype=datatype,
        history_length=history_length,
        pred_length=pred_length,
        valid_length=valid_length,
        test_length=test_length,
        csv_path=csv_path,
        value_col=value_col,
        time_col=time_col,
        daily_agg=daily_agg,
    )

    train_dataset = Forecasting_Dataset(
        mode="train",
        main_data=main_data,
        mask_data=mask_data,
        mean_data=mean_data,
        std_data=std_data,
        history_length=history_length,
        pred_length=pred_length,
        valid_length=valid_length,
        test_length=test_length,
    )
    valid_dataset = Forecasting_Dataset(
        mode="valid",
        main_data=main_data,
        mask_data=mask_data,
        mean_data=mean_data,
        std_data=std_data,
        history_length=history_length,
        pred_length=pred_length,
        valid_length=valid_length,
        test_length=test_length,
    )
    test_dataset = Forecasting_Dataset(
        mode="test",
        main_data=main_data,
        mask_data=mask_data,
        mean_data=mean_data,
        std_data=std_data,
        history_length=history_length,
        pred_length=pred_length,
        valid_length=valid_length,
        test_length=test_length,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=1)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=0)

    scaler = torch.from_numpy(train_dataset.std_data).to(device).float()
    mean_scaler = torch.from_numpy(train_dataset.mean_data).to(device).float()
    return train_loader, valid_loader, test_loader, scaler, mean_scaler
