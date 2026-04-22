import argparse
import datetime
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from main_model import CSDI_Forecasting
from utils import train


class DailyCurveDataset(Dataset):
    def __init__(self, curves_norm):
        # curves_norm: (num_days, intraday_steps)
        self.curves = curves_norm.astype(np.float32)
        self.intraday_steps = self.curves.shape[1]
        self.mask = np.ones((self.intraday_steps, 1), dtype=np.float32)
        self.gt_mask = np.zeros((self.intraday_steps, 1), dtype=np.float32)
        self.timepoints = np.arange(self.intraday_steps, dtype=np.float32)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, idx):
        curve = self.curves[idx].reshape(self.intraday_steps, 1)
        return {
            "observed_data": curve,
            "observed_mask": self.mask.copy(),
            "gt_mask": self.gt_mask.copy(),
            "timepoints": self.timepoints.copy(),
            "feature_id": np.array([0], dtype=np.float32),
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rmse_distance_matrix(a, b):
    # a: (N,D), b: (M,D) -> (N,M)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.mean(diff * diff, axis=2))


def earth_mover_distance_matrix(a, b):
    # 1D Wasserstein over curve values using sorted supports (equal length curves).
    a_sorted = np.sort(a, axis=1)
    b_sorted = np.sort(b, axis=1)
    diff = np.abs(a_sorted[:, None, :] - b_sorted[None, :, :])
    return np.mean(diff, axis=2)


def z_normalize_rows(x, eps=1e-6):
    mu = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (x - mu) / std


def kmeans_numpy(x, n_clusters, max_iter=100, seed=1):
    n = len(x)
    if n_clusters <= 0 or n_clusters > n:
        raise ValueError("num_clusters must be in [1, num_generated]")

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=n_clusters, replace=False)
    centers = x[init_idx].copy()
    labels = np.zeros(n, dtype=np.int64)

    for _ in range(max_iter):
        dist = rmse_distance_matrix(x, centers)
        new_labels = np.argmin(dist, axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            members = x[labels == c]
            if len(members) == 0:
                farthest_idx = np.argmax(np.min(dist, axis=1))
                centers[c] = x[farthest_idx]
            else:
                centers[c] = members.mean(axis=0)

    dist = rmse_distance_matrix(x, centers)
    inertia = float(np.sum(np.min(dist, axis=1) ** 2))
    return centers, labels, inertia


def kshape_like_numpy(x, n_clusters, max_iter=100, seed=1):
    # Approximate k-shape behavior: z-normalize each curve then kmeans in shape space.
    x_shape = z_normalize_rows(x)
    centers_shape, labels, inertia = kmeans_numpy(x_shape, n_clusters, max_iter=max_iter, seed=seed)

    # Convert cluster centers back to original scale with member-wise averaging (for interpretability).
    centers_real = np.zeros((n_clusters, x.shape[1]), dtype=np.float64)
    for c in range(n_clusters):
        members = x[labels == c]
        if len(members) == 0:
            centers_real[c] = x[np.random.randint(0, len(x))]
        else:
            centers_real[c] = members.mean(axis=0)
    return centers_real, labels, inertia


def infer_base_minutes(ts):
    dt = ts.diff().dropna().dt.total_seconds().to_numpy() / 60.0
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("cannot infer base time interval")
    return int(round(np.median(dt)))


def build_daily_matrix(csv_path, value_col, time_col, samples_per_day=None, min_valid_ratio=0.9):
    frame = pd.read_csv(csv_path)
    if time_col not in frame.columns:
        raise ValueError(f"time column '{time_col}' not found")
    if value_col not in frame.columns:
        raise ValueError(f"value column '{value_col}' not found")

    frame = frame[[time_col, value_col]].copy()
    frame[time_col] = pd.to_datetime(frame[time_col], errors="coerce")
    frame = frame.dropna(subset=[time_col, value_col]).sort_values(time_col)
    if len(frame) < 10:
        raise ValueError("not enough rows after cleaning")

    base_minutes = infer_base_minutes(frame[time_col])
    if samples_per_day is None:
        samples_per_day = int(round(24 * 60 / base_minutes))
    if samples_per_day <= 0:
        raise ValueError("samples_per_day must be positive")

    minute_of_day = frame[time_col].dt.hour * 60 + frame[time_col].dt.minute
    slot = (minute_of_day // base_minutes).astype(int).clip(lower=0, upper=samples_per_day - 1)
    day = frame[time_col].dt.floor("D")

    wide = (
        pd.DataFrame({"day": day, "slot": slot, "v": frame[value_col].to_numpy()})
        .groupby(["day", "slot"], as_index=False)["v"]
        .mean()
        .pivot(index="day", columns="slot", values="v")
        .reindex(columns=np.arange(samples_per_day))
        .sort_index()
    )

    valid_ratio = wide.notna().mean(axis=1)
    wide = wide[valid_ratio >= min_valid_ratio]
    if len(wide) == 0:
        raise ValueError("no day satisfies min_valid_ratio")
    wide = wide.interpolate(axis=1, limit_direction="both").ffill(axis=1).bfill(axis=1).dropna()
    if len(wide) == 0:
        raise ValueError("daily matrix empty after filling")
    return wide, base_minutes, samples_per_day


def generate_unconditional_scenarios(model, num_generated, intraday_steps, scaler, mean, device, gen_batch_size):
    model.eval()
    outputs = []
    with torch.no_grad():
        remain = num_generated
        while remain > 0:
            cur = min(remain, gen_batch_size)
            batch = {
                "observed_data": torch.zeros((1, intraday_steps, 1), device=device),
                "observed_mask": torch.ones((1, intraday_steps, 1), device=device),
                "gt_mask": torch.zeros((1, intraday_steps, 1), device=device),
                "timepoints": torch.arange(intraday_steps, device=device).float().unsqueeze(0),
                "feature_id": torch.zeros((1, 1), device=device),
            }
            samples, _, _, _, _ = model.evaluate(batch, n_samples=cur)
            s = samples[0, :, 0, :].detach().cpu().numpy()  # (cur, intraday_steps)
            outputs.append(s)
            remain -= cur
    gen_norm = np.concatenate(outputs, axis=0)
    return gen_norm * scaler[None, :] + mean[None, :]


def cluster_generated(generated, method, num_clusters, max_iter, seed):
    method = method.lower()
    if method == "kmeans":
        return (*kmeans_numpy(generated, num_clusters, max_iter=max_iter, seed=seed), method)
    if method == "kshape":
        return (*kshape_like_numpy(generated, num_clusters, max_iter=max_iter, seed=seed), method)
    raise ValueError("cluster_method must be one of: kshape, kmeans")


def _cluster_covariance_members(generated, labels, centers, reg_eps=1e-3):
    n_clusters = len(centers)
    d = generated.shape[1]
    inv_cov = []
    for c in range(n_clusters):
        members = generated[labels == c]
        if len(members) < 2:
            cov = np.eye(d) * reg_eps
        else:
            cov = np.cov(members, rowvar=False)
            cov = cov + np.eye(d) * reg_eps
        inv_cov.append(np.linalg.pinv(cov))
    return inv_cov


def _diag_gaussian_logpdf(x, mu, var, eps=1e-6):
    var = np.clip(var, eps, None)
    z = (x - mu) ** 2 / var
    return -0.5 * (np.sum(z, axis=1) + np.sum(np.log(2 * np.pi * var)))


def compute_coverage(generated, centers, labels, future, method, threshold_quantile=0.9):
    method = method.lower()
    gen_to_center_rmse = rmse_distance_matrix(generated, centers)
    fut_to_center_rmse = rmse_distance_matrix(future, centers)
    fut_label = np.argmin(fut_to_center_rmse, axis=1)

    if method == "center_radius":
        radii = np.zeros(len(centers), dtype=np.float64)
        for c in range(len(centers)):
            d = gen_to_center_rmse[labels == c, c]
            radii[c] = 0.0 if len(d) == 0 else float(np.quantile(d, threshold_quantile))
        fut_dist = fut_to_center_rmse[np.arange(len(future)), fut_label]
        covered = fut_dist <= radii[fut_label]
        score = fut_dist
        threshold = radii[fut_label]

    elif method == "mahalanobis":
        inv_cov = _cluster_covariance_members(generated, labels, centers)
        gen_md = np.zeros(len(generated), dtype=np.float64)
        for i in range(len(generated)):
            c = labels[i]
            delta = generated[i] - centers[c]
            gen_md[i] = float(np.sqrt(np.maximum(delta @ inv_cov[c] @ delta, 0.0)))
        cluster_thr = np.zeros(len(centers), dtype=np.float64)
        for c in range(len(centers)):
            d = gen_md[labels == c]
            cluster_thr[c] = 0.0 if len(d) == 0 else float(np.quantile(d, threshold_quantile))

        fut_md = np.zeros(len(future), dtype=np.float64)
        for i in range(len(future)):
            c = fut_label[i]
            delta = future[i] - centers[c]
            fut_md[i] = float(np.sqrt(np.maximum(delta @ inv_cov[c] @ delta, 0.0)))
        covered = fut_md <= cluster_thr[fut_label]
        score = fut_md
        threshold = cluster_thr[fut_label]

    elif method == "density_threshold":
        # Diagonal Gaussian per cluster for stability in high dimensions.
        mu = centers
        var = np.zeros_like(centers, dtype=np.float64)
        for c in range(len(centers)):
            members = generated[labels == c]
            if len(members) < 2:
                var[c] = np.ones(centers.shape[1], dtype=np.float64)
            else:
                var[c] = members.var(axis=0) + 1e-3

        gen_lp = np.zeros(len(generated), dtype=np.float64)
        for i in range(len(generated)):
            c = labels[i]
            gen_lp[i] = _diag_gaussian_logpdf(generated[i : i + 1], mu[c], var[c])[0]
        cluster_thr = np.zeros(len(centers), dtype=np.float64)
        for c in range(len(centers)):
            d = gen_lp[labels == c]
            cluster_thr[c] = -np.inf if len(d) == 0 else float(np.quantile(d, 1 - threshold_quantile))

        fut_lp = np.zeros(len(future), dtype=np.float64)
        for i in range(len(future)):
            c = fut_label[i]
            fut_lp[i] = _diag_gaussian_logpdf(future[i : i + 1], mu[c], var[c])[0]
        covered = fut_lp >= cluster_thr[fut_label]
        score = fut_lp
        threshold = cluster_thr[fut_label]

    elif method == "earth_mover":
        gen_to_center_emd = earth_mover_distance_matrix(generated, centers)
        fut_to_center_emd = earth_mover_distance_matrix(future, centers)
        fut_label = np.argmin(fut_to_center_emd, axis=1)
        cluster_thr = np.zeros(len(centers), dtype=np.float64)
        for c in range(len(centers)):
            d = gen_to_center_emd[labels == c, c]
            cluster_thr[c] = 0.0 if len(d) == 0 else float(np.quantile(d, threshold_quantile))
        fut_dist = fut_to_center_emd[np.arange(len(future)), fut_label]
        covered = fut_dist <= cluster_thr[fut_label]
        score = fut_dist
        threshold = cluster_thr[fut_label]

    else:
        raise ValueError(
            "coverage_method must be one of: mahalanobis, center_radius, density_threshold, earth_mover"
        )

    return {
        "future_label": fut_label,
        "score": score,
        "threshold": threshold,
        "covered": covered,
        "coverage_ratio": float(np.mean(covered)),
        "method": method,
        "threshold_quantile": threshold_quantile,
    }


def plot_generated_scenarios(generated, save_path, max_show=200):
    plt.figure(figsize=(12, 5))
    show = generated[:max_show]
    x = np.arange(1, show.shape[1] + 1)
    for i in range(show.shape[0]):
        plt.plot(x, show[i], color="#4c72b0", alpha=0.12, linewidth=1.0)
    plt.title(f"Generated scenarios (showing {show.shape[0]})")
    plt.xlabel("intraday step")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_generated_vs_future(generated, future, save_path):
    plt.figure(figsize=(12, 5))
    x = np.arange(1, generated.shape[1] + 1)
    for i in range(generated.shape[0]):
        plt.plot(x, generated[i], color="#4c72b0", alpha=0.08, linewidth=0.9)
    for i in range(future.shape[0]):
        plt.plot(x, future[i], color="#d62728", alpha=0.12, linewidth=1.0)
    plt.title("Generated scenarios (blue) and all future curves (red)")
    plt.xlabel("intraday step")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_cluster_centers(centers, save_path):
    plt.figure(figsize=(12, 5))
    x = np.arange(1, centers.shape[1] + 1)
    for i in range(centers.shape[0]):
        plt.plot(x, centers[i], linewidth=2.0, label=f"center {i}")
    plt.title("Cluster centers of generated scenarios")
    plt.xlabel("intraday step")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_center_vs_nearest_future_per_cluster(centers, future, future_dates, out_dir):
    dist = rmse_distance_matrix(centers, future)
    nearest_idx = np.argmin(dist, axis=1)
    x = np.arange(1, centers.shape[1] + 1)
    rows = []
    for c in range(centers.shape[0]):
        i = int(nearest_idx[c])
        d = float(dist[c, i])
        day = str(future_dates[i].date())
        fig_path = os.path.join(out_dir, f"cluster_{c}_nearest_future.png")
        plt.figure(figsize=(10, 4))
        plt.plot(x, centers[c], color="#1f4e79", linewidth=2.2, label=f"cluster {c} center")
        plt.plot(x, future[i], color="#d62728", linestyle="--", linewidth=2.0, label=f"nearest future ({day})")
        plt.title(f"Cluster {c}: center vs nearest future (RMSE={d:.2f})")
        plt.xlabel("intraday step")
        plt.ylabel("active_power_kw")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=180)
        plt.close()
        rows.append({"cluster_id": c, "nearest_future_idx": i, "nearest_future_date": day, "rmse": d, "figure": fig_path})
    return rows


def plot_generated_vs_nearest_future_each(generated, future, future_dates, out_dir, max_plots=200):
    dist = rmse_distance_matrix(generated, future)
    nearest_idx = np.argmin(dist, axis=1)
    x = np.arange(1, generated.shape[1] + 1)
    rows = []
    show_n = min(len(generated), max_plots)
    for g in range(show_n):
        i = int(nearest_idx[g])
        d = float(dist[g, i])
        day = str(future_dates[i].date())
        fig_path = os.path.join(out_dir, f"scenario_{g}_nearest_future.png")
        plt.figure(figsize=(10, 4))
        plt.plot(x, generated[g], color="#1f4e79", linewidth=2.0, label=f"generated scenario {g}")
        plt.plot(x, future[i], color="#d62728", linestyle="--", linewidth=2.0, label=f"nearest future ({day})")
        plt.title(f"Scenario {g}: nearest future RMSE={d:.2f}")
        plt.xlabel("intraday step")
        plt.ylabel("active_power_kw")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=180)
        plt.close()
        rows.append(
            {
                "scenario_id": g,
                "nearest_future_idx": i,
                "nearest_future_date": day,
                "rmse": d,
                "figure": fig_path,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Date-agnostic unconditional diffusion scenario generation + clustering + future coverage"
    )
    parser.add_argument("--config", type=str, default="base_unconditional_cluster.yaml")
    parser.add_argument("--csv_path", type=str, default="data/P1ending_cleaned_en.csv")
    parser.add_argument("--value_col", type=str, default="active_power_kw")
    parser.add_argument("--time_col", type=str, default="date")
    parser.add_argument("--samples_per_day", type=int, default=None)
    parser.add_argument("--min_valid_ratio", type=float, default=0.9)
    parser.add_argument("--train_months", type=int, default=6)
    parser.add_argument("--num_generated", type=int, default=200)
    parser.add_argument("--num_clusters", type=int, default=10)
    parser.add_argument("--cluster_method", type=str, default="kshape", choices=["kshape", "kmeans"])
    parser.add_argument(
        "--coverage_method",
        type=str,
        default="mahalanobis",
        choices=["mahalanobis", "center_radius", "density_threshold", "earth_mover"],
    )
    parser.add_argument("--coverage_threshold_quantile", type=float, default=0.9)
    parser.add_argument("--max_kmeans_iter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--gen_batch_size", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--modelfolder", type=str, default="")
    parser.add_argument("--plot_each_generated_nearest", action="store_true")
    parser.add_argument("--max_nearest_plots", type=int, default=200)
    parser.add_argument("--rated_power_kw", type=float, default=2500.0)
    parser.add_argument("--min_power_kw", type=float, default=0.0)
    parser.add_argument("--distribution_loss", type=str, default="wasserstein", choices=["none", "wasserstein", "kl"])
    parser.add_argument("--distribution_loss_weight", type=float, default=0.1)
    args = parser.parse_args()

    if args.min_power_kw >= args.rated_power_kw:
        raise ValueError("min_power_kw must be smaller than rated_power_kw")

    set_seed(args.seed)
    with open(os.path.join("config", args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size

    # Force unconditional generation and distribution-constrained objective.
    config["model"]["is_unconditional"] = 1
    config["model"]["num_sample_features"] = 1
    config["model"]["distribution_loss"] = args.distribution_loss
    config["model"]["distribution_loss_weight"] = args.distribution_loss_weight

    daily, base_minutes, samples_per_day = build_daily_matrix(
        args.csv_path,
        args.value_col,
        args.time_col,
        samples_per_day=args.samples_per_day,
        min_valid_ratio=args.min_valid_ratio,
    )
    dates = daily.index
    curves = daily.to_numpy(dtype=np.float32)
    curves = np.clip(curves, args.min_power_kw, args.rated_power_kw)

    cutoff_date = dates.min() + pd.DateOffset(months=args.train_months)
    train_mask = dates < cutoff_date
    future_mask = dates >= cutoff_date
    if train_mask.sum() <= 0 or future_mask.sum() <= 0:
        raise ValueError("train/future split is empty; adjust train_months")

    train_curves = curves[train_mask]
    future_curves = curves[future_mask]
    future_dates = dates[future_mask]

    mean = train_curves.mean(axis=0).astype(np.float32)
    std = train_curves.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    train_norm = ((train_curves - mean[None, :]) / std[None, :]).astype(np.float32)

    train_loader = DataLoader(
        DailyCurveDataset(train_norm),
        batch_size=config["train"]["batch_size"],
        shuffle=True,
    )

    device = torch.device(args.device)
    model = CSDI_Forecasting(config, str(device), target_dim=1).to(device)

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join("save", f"uncond_cluster_{current_time}")
    os.makedirs(folder, exist_ok=True)

    if args.modelfolder == "":
        train(model, config["train"], train_loader, valid_loader=None, foldername=folder)
    else:
        model_path = os.path.join("save", args.modelfolder, "model.pth")
        model.load_state_dict(torch.load(model_path, map_location=device))

    generated = generate_unconditional_scenarios(
        model=model,
        num_generated=args.num_generated,
        intraday_steps=samples_per_day,
        scaler=std,
        mean=mean,
        device=device,
        gen_batch_size=args.gen_batch_size,
    )
    generated = np.clip(generated, args.min_power_kw, args.rated_power_kw)
    future_curves = np.clip(future_curves, args.min_power_kw, args.rated_power_kw)

    centers, gen_labels, inertia, cluster_method = cluster_generated(
        generated=generated,
        method=args.cluster_method,
        num_clusters=args.num_clusters,
        max_iter=args.max_kmeans_iter,
        seed=args.seed,
    )
    cover = compute_coverage(
        generated=generated,
        centers=centers,
        labels=gen_labels,
        future=future_curves,
        method=args.coverage_method,
        threshold_quantile=args.coverage_threshold_quantile,
    )

    fig_generated = os.path.join(folder, "generated_scenarios_all.png")
    fig_overlay = os.path.join(folder, "generated_vs_all_future.png")
    fig_centers = os.path.join(folder, "cluster_centers.png")
    plot_generated_scenarios(generated, fig_generated, max_show=args.num_generated)
    plot_generated_vs_future(generated, future_curves, fig_overlay)
    plot_cluster_centers(centers, fig_centers)

    nearest_rows = plot_center_vs_nearest_future_per_cluster(
        centers, future_curves, future_dates, out_dir=folder
    )
    if args.plot_each_generated_nearest:
        scenario_rows = plot_generated_vs_nearest_future_each(
            generated,
            future_curves,
            future_dates,
            out_dir=folder,
            max_plots=args.max_nearest_plots,
        )
        pd.DataFrame(scenario_rows).to_csv(
            os.path.join(folder, "scenario_nearest_future.csv"),
            index=False,
            encoding="utf-8-sig",
        )

    np.save(os.path.join(folder, "generated_scenarios.npy"), generated)
    np.save(os.path.join(folder, "cluster_centers.npy"), centers)
    np.save(os.path.join(folder, "future_curves.npy"), future_curves)

    future_df = pd.DataFrame(
        {
            "date": [str(d.date()) for d in future_dates],
            "cluster_id": cover["future_label"].astype(int),
            "score": cover["score"],
            "threshold": cover["threshold"],
            "covered": cover["covered"].astype(int),
        }
    )
    future_df.to_csv(os.path.join(folder, "future_coverage_details.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(nearest_rows).to_csv(os.path.join(folder, "cluster_nearest_future.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "cutoff_date": str(cutoff_date),
        "base_minutes": int(base_minutes),
        "samples_per_day": int(samples_per_day),
        "num_train_days": int(train_mask.sum()),
        "num_future_days": int(future_mask.sum()),
        "num_generated": int(args.num_generated),
        "num_clusters": int(args.num_clusters),
        "cluster_method": cluster_method,
        "coverage_method": cover["method"],
        "coverage_threshold_quantile": float(cover["threshold_quantile"]),
        "coverage_ratio": float(cover["coverage_ratio"]),
        "kmeans_inertia": float(inertia),
        "rated_power_kw": float(args.rated_power_kw),
        "min_power_kw": float(args.min_power_kw),
        "distribution_loss": config["model"]["distribution_loss"],
        "distribution_loss_weight": float(config["model"]["distribution_loss_weight"]),
        "figures": {
            "generated_scenarios_all": fig_generated,
            "generated_vs_all_future": fig_overlay,
            "cluster_centers": fig_centers,
            "cluster_nearest_future_each": "cluster_<id>_nearest_future.png",
            "scenario_nearest_future_each": "scenario_<id>_nearest_future.png (if enabled)",
        },
    }
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    run_cfg = {"args": vars(args), "model_config": config, "cutoff_date": str(cutoff_date)}
    with open(os.path.join(folder, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2, ensure_ascii=False)

    print("saved_folder:", folder)
    print("cluster_method:", cluster_method)
    print("coverage_method:", cover["method"])
    print("coverage_ratio:", round(cover["coverage_ratio"], 4))
    print("num_train_days:", int(train_mask.sum()), "num_future_days:", int(future_mask.sum()))
    print("saved:", os.path.join(folder, "summary.json"))


if __name__ == "__main__":
    main()
