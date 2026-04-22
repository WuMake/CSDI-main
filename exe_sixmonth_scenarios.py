import argparse
import datetime
import json
import os
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from main_model import CSDI_Forecasting
from utils import train


class WindowDataset(Dataset):
    def __init__(self, norm_data, history_length, pred_length, use_index):
        self.norm_data = norm_data.astype(np.float32)
        self.history_length = history_length
        self.pred_length = pred_length
        self.seq_length = history_length + pred_length
        self.use_index = np.array(use_index, dtype=np.int64)
        self.mask = np.ones_like(self.norm_data, dtype=np.float32)

    def __len__(self):
        return len(self.use_index)

    def __getitem__(self, idx):
        start = self.use_index[idx]
        end = start + self.seq_length
        observed_data = self.norm_data[start:end]
        observed_mask = self.mask[start:end]
        gt_mask = observed_mask.copy()
        gt_mask[-self.pred_length :] = 0.0
        return {
            "observed_data": observed_data,
            "observed_mask": observed_mask,
            "gt_mask": gt_mask,
            "timepoints": np.arange(self.seq_length, dtype=np.float32),
            "feature_id": np.arange(self.norm_data.shape[1], dtype=np.float32),
            "window_start": np.int64(start),
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_daily_profile_matrix(csv_path, value_col, time_col, samples_per_day=None):
    frame = pd.read_csv(csv_path)
    if time_col not in frame.columns:
        raise ValueError(f"time column '{time_col}' not found in {csv_path}")
    if value_col not in frame.columns:
        raise ValueError(f"value column '{value_col}' not found in {csv_path}")

    frame[time_col] = pd.to_datetime(frame[time_col], errors="coerce")
    frame = frame.dropna(subset=[time_col, value_col]).sort_values(time_col)
    if len(frame) < 3:
        raise ValueError("not enough rows in csv")

    dt = frame[time_col].diff().dropna()
    dt_min = dt.dt.total_seconds().to_numpy() / 60.0
    dt_min = dt_min[dt_min > 0]
    if len(dt_min) == 0:
        raise ValueError("cannot infer time interval from timestamps")
    base_minutes = int(round(np.median(dt_min)))
    if base_minutes <= 0:
        raise ValueError("invalid inferred base interval")

    if samples_per_day is None:
        samples_per_day = int(round(24 * 60 / base_minutes))
    if samples_per_day <= 0:
        raise ValueError("samples_per_day must be positive")

    minute_of_day = frame[time_col].dt.hour * 60 + frame[time_col].dt.minute
    slot = (minute_of_day // base_minutes).astype(int)
    slot = slot.clip(lower=0, upper=samples_per_day - 1)

    day = frame[time_col].dt.floor("D")
    wide = (
        pd.DataFrame({"day": day, "slot": slot, "v": frame[value_col].to_numpy()})
        .groupby(["day", "slot"], as_index=False)["v"]
        .mean()
        .pivot(index="day", columns="slot", values="v")
        .reindex(columns=np.arange(samples_per_day))
        .sort_index()
    )

    # keep one sample per day by completing small intraday gaps
    wide = wide.interpolate(axis=1, limit_direction="both").ffill(axis=1).bfill(axis=1)
    wide = wide.dropna()
    if wide.empty:
        raise ValueError("daily profile matrix is empty after preprocessing")
    return wide, base_minutes


def build_indices(total_len, seq_length, train_len, history_length, stride):
    train_last_start = train_len - seq_length
    if train_last_start < 0:
        raise ValueError("training period too short for history_length + pred_length")
    train_idx = np.arange(0, train_last_start + 1, 1)

    eval_start = train_len - history_length
    eval_last_start = total_len - seq_length
    if eval_start > eval_last_start:
        raise ValueError("future period too short for evaluation windows")
    eval_idx = np.arange(eval_start, eval_last_start + 1, stride)
    return train_idx, eval_idx


def denormalize(x, scaler, mean):
    return x * scaler + mean


def evaluate_scenarios(model, loader, nsample, scaler_t, mean_t, pred_length, device):
    scaler = scaler_t.detach().cpu().numpy().reshape(1, 1, 1, -1)
    mean = mean_t.detach().cpu().numpy().reshape(1, 1, 1, -1)

    all_samples = []
    all_target = []
    all_eval = []
    all_start = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            window_start = batch["window_start"].numpy()
            samples, c_target, eval_points, _, _ = model.evaluate(batch, nsample)

            samples = samples.permute(0, 1, 3, 2)  # (B,nsample,L,K)
            c_target = c_target.permute(0, 2, 1)   # (B,L,K)
            eval_points = eval_points.permute(0, 2, 1)

            all_samples.append(samples.detach().cpu().numpy())
            all_target.append(c_target.detach().cpu().numpy())
            all_eval.append(eval_points.detach().cpu().numpy())
            all_start.append(window_start)

    all_samples = np.concatenate(all_samples, axis=0)
    all_target = np.concatenate(all_target, axis=0)
    all_eval = np.concatenate(all_eval, axis=0)
    all_start = np.concatenate(all_start, axis=0)

    all_samples_denorm = denormalize(all_samples, scaler, mean)
    all_target_denorm = denormalize(all_target, scaler.reshape(1, 1, -1), mean.reshape(1, 1, -1))

    pred_slice = slice(-pred_length, None)
    samples_pred = all_samples_denorm[:, :, pred_slice, :]  # (N,nsample,pred,K)
    target_pred = all_target_denorm[:, pred_slice, :]       # (N,pred,K)
    eval_pred = all_eval[:, pred_slice, :]

    return {
        "samples": all_samples_denorm,
        "target": all_target_denorm,
        "eval_points": all_eval,
        "samples_pred": samples_pred,
        "target_pred": target_pred,
        "eval_pred": eval_pred,
        "window_start": all_start,
    }


def compute_coverage(samples_pred, target_pred, eval_pred, levels=(0.5, 0.8, 0.9)):
    out = {}
    valid = eval_pred > 0.5
    for level in levels:
        low_q = (1.0 - level) / 2.0
        high_q = 1.0 - low_q
        q_low = np.quantile(samples_pred, low_q, axis=1)
        q_high = np.quantile(samples_pred, high_q, axis=1)
        covered = (target_pred >= q_low) & (target_pred <= q_high) & valid
        denom = np.maximum(valid.sum(), 1)
        overall = covered.sum() / denom

        horizon_cov = []
        for h in range(target_pred.shape[1]):
            valid_h = valid[:, h, :]
            covered_h = covered[:, h, :]
            denom_h = np.maximum(valid_h.sum(), 1)
            horizon_cov.append(float(covered_h.sum() / denom_h))
        out[f"cov_{int(level*100)}"] = {
            "overall": float(overall),
            "horizon": horizon_cov,
        }
    return out


def _future_distance_ranking(result, case_idx):
    # If K>1 (intraday profile), use all features for distance.
    pred_samples_full = result["samples_pred"][case_idx]       # (k,pred_days,K)
    pred_target_full = result["target_pred"][case_idx]         # (pred_days,K)
    rmse = np.sqrt(np.mean((pred_samples_full - pred_target_full[None, :, :]) ** 2, axis=(1, 2)))
    order = np.argsort(rmse)
    return order, rmse


def plot_case(result, date_index, history_length, pred_length, case_idx, save_path):
    # show day-level summary (intraday mean) for readability
    samples = result["samples"][case_idx].mean(axis=-1)  # (nsample,L)
    target = result["target"][case_idx].mean(axis=-1)    # (L,)
    x = np.arange(samples.shape[1])
    hist_mask = x < history_length
    fut_mask = x >= history_length

    q10 = np.quantile(samples, 0.10, axis=0)
    q50 = np.quantile(samples, 0.50, axis=0)
    q90 = np.quantile(samples, 0.90, axis=0)

    start = int(result["window_start"][case_idx])
    ds = date_index[start : start + history_length + pred_length]

    plt.figure(figsize=(12, 5))
    plt.plot(ds[hist_mask], target[hist_mask], color="black", linewidth=2.0, label="history(day mean)")
    plt.plot(ds[fut_mask], target[fut_mask], color="#d62728", linestyle="--", linewidth=2.0, label="future truth(day mean)")
    for i in range(min(samples.shape[0], 30)):
        plt.plot(ds[fut_mask], samples[i, fut_mask], color="#4c72b0", alpha=0.12, linewidth=1.0)
    plt.fill_between(ds[fut_mask], q10[fut_mask], q90[fut_mask], color="#4c72b0", alpha=0.25, label="P10-P90")
    plt.plot(ds[fut_mask], q50[fut_mask], color="#1f4e79", linewidth=2.0, label="scenario median")
    plt.title(f"Scenario generation (case={case_idx}, day-mean view)")
    plt.xlabel("date")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_nearest_future_samples(result, pred_length, samples_per_day, case_idx, top_n, save_path):
    order, rmse = _future_distance_ranking(result, case_idx)
    top_n = min(top_n, len(order))
    idx = order[:top_n]

    true_future = result["target_pred"][case_idx].reshape(pred_length * samples_per_day)
    x = np.arange(1, len(true_future) + 1)

    plt.figure(figsize=(12, 5))
    plt.plot(x, true_future, color="#d62728", linewidth=2.2, label="future truth")
    for rank, sidx in enumerate(idx, start=1):
        scen = result["samples_pred"][case_idx, sidx].reshape(pred_length * samples_per_day)
        plt.plot(
            x,
            scen,
            linewidth=1.4,
            alpha=0.9,
            label=f"top{rank} scenario#{int(sidx)} rmse={rmse[sidx]:.2f}",
        )
    plt.title(f"Nearest generated scenarios to future (case={case_idx})")
    plt.xlabel("future step (flattened day x intraday)")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_coverage(coverage, pred_length, save_path):
    x = np.arange(1, pred_length + 1)
    plt.figure(figsize=(10, 5))
    for key, value in coverage.items():
        y = np.array(value["horizon"])
        label = f"{key} overall={value['overall']:.3f}"
        plt.plot(x, y, marker="o", linewidth=1.8, label=label)
    plt.ylim(0, 1)
    plt.xlabel("forecast day step")
    plt.ylabel("empirical coverage")
    plt.title("Coverage by forecast horizon")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_k_comparison(coverage_by_k, save_path):
    ks = sorted(coverage_by_k.keys())
    plt.figure(figsize=(10, 5))
    for cov_key in ["cov_50", "cov_80", "cov_90"]:
        vals = [coverage_by_k[k][cov_key]["overall"] for k in ks]
        plt.plot(ks, vals, marker="o", linewidth=1.8, label=cov_key)
    plt.ylim(0, 1)
    plt.xlabel("k scenarios")
    plt.ylabel("overall empirical coverage")
    plt.title("Coverage vs k")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train on first 6 months and generate future scenarios")
    parser.add_argument("--config", type=str, default="base_forecasting_p1_daily.yaml")
    parser.add_argument("--csv_path", type=str, default="data/P1ending_cleaned_en.csv")
    parser.add_argument("--value_col", type=str, default="active_power_kw")
    parser.add_argument("--time_col", type=str, default="date")
    parser.add_argument("--samples_per_day", type=int, default=None, help="e.g. 96 for 15-min data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--history_length", type=int, default=30)
    parser.add_argument("--pred_length", type=int, default=7)
    parser.add_argument("--train_months", type=int, default=6)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--k_scenarios", type=int, default=100)
    parser.add_argument("--k_list", type=str, default="", help="comma separated, e.g. 20,50,100,200")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--modelfolder", type=str, default="")
    parser.add_argument("--case_idx", type=int, default=0)
    parser.add_argument("--topn_nearest", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    stride = args.pred_length if args.stride is None else args.stride

    with open(os.path.join("config", args.config), "r") as f:
        config = yaml.safe_load(f)

    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size

    if args.k_list.strip():
        k_values = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
        if len(k_values) == 0:
            raise ValueError("k_list is empty after parsing")
        if min(k_values) <= 0:
            raise ValueError("all k values in k_list must be positive")
        k_values = sorted(set(k_values))
        k_scenarios = max(k_values)
    else:
        k_values = [args.k_scenarios]
        k_scenarios = args.k_scenarios

    daily_matrix, base_minutes = load_daily_profile_matrix(
        args.csv_path, args.value_col, args.time_col, args.samples_per_day
    )
    values = daily_matrix.to_numpy(dtype=np.float32)  # (num_days, intraday_steps)
    dates = daily_matrix.index
    samples_per_day = values.shape[1]

    cutoff_date = dates.min() + pd.DateOffset(months=args.train_months)
    train_mask = dates < cutoff_date
    train_len = int(train_mask.sum())
    if train_len <= 0:
        raise ValueError("no samples in first train_months period")

    train_values = values[:train_len]
    mean = train_values.mean(axis=0).astype(np.float32)
    std = train_values.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    norm = ((values - mean) / std).astype(np.float32)

    seq_length = args.history_length + args.pred_length
    train_idx, eval_idx = build_indices(
        total_len=len(norm),
        seq_length=seq_length,
        train_len=train_len,
        history_length=args.history_length,
        stride=stride,
    )

    train_dataset = WindowDataset(norm, args.history_length, args.pred_length, train_idx)
    eval_dataset = WindowDataset(norm, args.history_length, args.pred_length, eval_idx)
    train_loader = DataLoader(train_dataset, batch_size=config["train"]["batch_size"], shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=config["train"]["batch_size"], shuffle=False)

    device = torch.device(args.device)
    config["model"]["num_sample_features"] = samples_per_day
    model = CSDI_Forecasting(config, str(device), target_dim=samples_per_day).to(device)

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    foldername = os.path.join("save", f"sixmonth_scenarios_{current_time}")
    os.makedirs(foldername, exist_ok=True)

    run_config = {
        "args": vars(args),
        "cutoff_date": str(cutoff_date),
        "train_rows": int(train_len),
        "total_rows": int(len(norm)),
        "intraday_steps": int(samples_per_day),
        "base_minutes": int(base_minutes),
        "train_windows": int(len(train_dataset)),
        "eval_windows": int(len(eval_dataset)),
        "model_config": config,
        "k_values_eval": k_values,
    }
    with open(os.path.join(foldername, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    if args.modelfolder == "":
        train(model, config["train"], train_loader, valid_loader=None, foldername=foldername)
    else:
        model_path = os.path.join("save", args.modelfolder, "model.pth")
        model.load_state_dict(torch.load(model_path, map_location=device))

    scaler_t = torch.from_numpy(std).to(device).float()
    mean_t = torch.from_numpy(mean).to(device).float()
    result = evaluate_scenarios(
        model=model,
        loader=eval_loader,
        nsample=k_scenarios,
        scaler_t=scaler_t,
        mean_t=mean_t,
        pred_length=args.pred_length,
        device=device,
    )
    coverage_by_k = {}
    for k in k_values:
        coverage_by_k[k] = compute_coverage(
            result["samples_pred"][:, :k, :, :],
            result["target_pred"],
            result["eval_pred"],
        )
    coverage = coverage_by_k[k_values[-1]]

    payload = {
        "result": result,
        "coverage": coverage,
        "coverage_by_k": coverage_by_k,
        "dates": dates.astype(str).tolist(),
        "history_length": args.history_length,
        "pred_length": args.pred_length,
        "cutoff_date": str(cutoff_date),
        "k_scenarios": k_scenarios,
        "k_values_eval": k_values,
    }
    out_pk = os.path.join(foldername, f"scenario_outputs_k{k_scenarios}.pk")
    with open(out_pk, "wb") as f:
        pickle.dump(payload, f)

    case_idx = int(np.clip(args.case_idx, 0, len(eval_dataset) - 1))
    case_fig = os.path.join(foldername, f"scenario_case_{case_idx}.png")
    nearest_fig = os.path.join(foldername, f"scenario_nearest_case_{case_idx}.png")
    cov_fig = os.path.join(foldername, "coverage_by_horizon.png")
    k_cmp_fig = os.path.join(foldername, "coverage_vs_k.png")
    plot_case(result, dates, args.history_length, args.pred_length, case_idx, case_fig)
    plot_nearest_future_samples(
        result,
        pred_length=args.pred_length,
        samples_per_day=samples_per_day,
        case_idx=case_idx,
        top_n=args.topn_nearest,
        save_path=nearest_fig,
    )
    plot_coverage(coverage, args.pred_length, cov_fig)
    plot_k_comparison(coverage_by_k, k_cmp_fig)

    print("cutoff_date:", cutoff_date)
    print("train windows:", len(train_dataset), "eval windows:", len(eval_dataset))
    for k in k_values:
        print(f"[k={k}]")
        for key, value in coverage_by_k[k].items():
            print(key, "overall=", round(value["overall"], 4))
    print("saved:", out_pk)
    print("saved:", case_fig)
    print("saved:", nearest_fig)
    print("saved:", cov_fig)
    print("saved:", k_cmp_fig)


if __name__ == "__main__":
    main()
