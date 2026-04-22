import argparse
import datetime
import json
import math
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


DEFAULT_VARIABLES = ["net_load", "wind", "pv", "price"]


def parse_variable_list(variables_text):
    variables = [item.strip() for item in variables_text.split(",") if item.strip()]
    if not variables:
        raise ValueError("variables cannot be empty")
    if len(set(variables)) != len(variables):
        raise ValueError("variables contain duplicates")
    return variables


def make_grid(num_items):
    cols = min(2, num_items)
    rows = int(math.ceil(num_items / cols))
    return rows, cols


class JointDailyDataset(Dataset):
    def __init__(self, curves_norm):
        self.curves = curves_norm.astype(np.float32)
        self.intraday_steps = self.curves.shape[1]
        self.num_variables = self.curves.shape[2]
        self.mask = np.ones((self.intraday_steps, self.num_variables), dtype=np.float32)
        self.gt_mask = np.zeros((self.intraday_steps, self.num_variables), dtype=np.float32)
        self.timepoints = np.arange(self.intraday_steps, dtype=np.float32)
        self.feature_id = np.arange(self.num_variables, dtype=np.int64)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, idx):
        return {
            "observed_data": self.curves[idx].copy(),
            "observed_mask": self.mask.copy(),
            "gt_mask": self.gt_mask.copy(),
            "timepoints": self.timepoints.copy(),
            "feature_id": self.feature_id.copy(),
        }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_joint_dataset(npz_path, expected_variables=None):
    bundle = np.load(npz_path, allow_pickle=True)
    data = bundle["data"].astype(np.float32)
    mask = bundle["mask"].astype(np.float32)
    day_index = bundle["day_index"]
    variable_names = bundle["variable_names"].tolist()
    base_minutes = int(bundle["base_minutes"])
    samples_per_day = int(bundle["samples_per_day"])
    node_id = str(bundle["node_id"])

    if data.ndim != 3:
        raise ValueError("expected data shape to be (num_days, samples_per_day, num_variables)")
    if mask.shape != data.shape:
        raise ValueError("mask shape must match data shape")
    if expected_variables is not None and variable_names != expected_variables:
        raise ValueError(f"dataset variables {variable_names} do not match requested variables {expected_variables}")
    return data, mask, day_index, variable_names, base_minutes, samples_per_day, node_id


def split_train_future(data, day_index, train_ratio):
    num_days = len(data)
    split_idx = max(1, min(num_days - 1, int(num_days * train_ratio)))
    return data[:split_idx], data[split_idx:], day_index[:split_idx], day_index[split_idx:], split_idx


def normalize_by_train(train_curves):
    mean = train_curves.mean(axis=0).astype(np.float32)
    std = train_curves.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    normalized = ((train_curves - mean[None, :, :]) / std[None, :, :]).astype(np.float32)
    return normalized, mean, std


def generate_unconditional_scenarios(model, num_generated, intraday_steps, num_variables, scaler, mean, device, gen_batch_size):
    model.eval()
    outputs = []
    with torch.no_grad():
        remain = num_generated
        while remain > 0:
            cur = min(remain, gen_batch_size)
            batch = {
                "observed_data": torch.zeros((1, intraday_steps, num_variables), device=device),
                "observed_mask": torch.ones((1, intraday_steps, num_variables), device=device),
                "gt_mask": torch.zeros((1, intraday_steps, num_variables), device=device),
                "timepoints": torch.arange(intraday_steps, device=device).float().unsqueeze(0),
                "feature_id": torch.arange(num_variables, device=device).long().unsqueeze(0),
            }
            samples, _, _, _, _ = model.evaluate(batch, n_samples=cur)
            outputs.append(samples[0].permute(0, 2, 1).detach().cpu().numpy())
            remain -= cur
    generated_norm = np.concatenate(outputs, axis=0)
    return generated_norm * scaler[None, :, :] + mean[None, :, :]


def save_generated_csv(generated, variable_names, output_csv):
    rows = []
    for scenario_id in range(generated.shape[0]):
        for step in range(generated.shape[1]):
            row = {"scenario_id": scenario_id, "step": step}
            for var_idx, var_name in enumerate(variable_names):
                row[var_name] = float(generated[scenario_id, step, var_idx])
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")


def plot_single_variable_generated(generated, variable_names, output_dir, max_show):
    show_n = min(max_show, generated.shape[0])
    x = np.arange(generated.shape[1])
    saved = {}
    for var_idx, var_name in enumerate(variable_names):
        fig, ax = plt.subplots(figsize=(12, 4))
        for i in range(show_n):
            ax.plot(x, generated[i, :, var_idx], color="#4c72b0", alpha=0.12, linewidth=1.0)
        ax.set_title(f"Generated scenarios: {var_name}")
        ax.set_xlabel("intraday step")
        ax.set_ylabel(var_name)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"generated_{var_name}.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        saved[var_name] = out_path
    return saved


def plot_single_variable_generated_vs_future(generated, future_curves, variable_names, output_dir, max_show_generated=80, max_show_future=80):
    show_g = min(max_show_generated, generated.shape[0])
    show_f = min(max_show_future, future_curves.shape[0])
    x = np.arange(generated.shape[1])
    saved = {}
    for var_idx, var_name in enumerate(variable_names):
        fig, ax = plt.subplots(figsize=(12, 4))
        for i in range(show_g):
            ax.plot(x, generated[i, :, var_idx], color="#4c72b0", alpha=0.08, linewidth=0.9)
        for i in range(show_f):
            ax.plot(x, future_curves[i, :, var_idx], color="#d62728", alpha=0.10, linewidth=0.9)
        ax.set_title(f"Generated (blue) vs future real days (red): {var_name}")
        ax.set_xlabel("intraday step")
        ax.set_ylabel(var_name)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"generated_vs_future_{var_name}.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        saved[var_name] = out_path
    return saved


def plot_joint_panels(curves, variable_names, output_png, title, max_show):
    show_n = min(max_show, curves.shape[0])
    x = np.arange(curves.shape[1])
    rows, cols = make_grid(len(variable_names))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.8 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    for var_idx, var_name in enumerate(variable_names):
        ax = axes[var_idx]
        for i in range(show_n):
            ax.plot(x, curves[i, :, var_idx], alpha=0.12, linewidth=1.0)
        ax.set_title(var_name)
        ax.grid(alpha=0.25)
    for ax in axes[len(variable_names):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def plot_joint_generated_vs_future_panels(generated, future_curves, variable_names, output_png, max_show_generated=80, max_show_future=80):
    show_g = min(max_show_generated, generated.shape[0])
    show_f = min(max_show_future, future_curves.shape[0])
    x = np.arange(generated.shape[1])
    rows, cols = make_grid(len(variable_names))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.8 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    for var_idx, var_name in enumerate(variable_names):
        ax = axes[var_idx]
        for i in range(show_g):
            ax.plot(x, generated[i, :, var_idx], color="#4c72b0", alpha=0.08, linewidth=0.9)
        for i in range(show_f):
            ax.plot(x, future_curves[i, :, var_idx], color="#d62728", alpha=0.10, linewidth=0.9)
        ax.set_title(var_name)
        ax.grid(alpha=0.25)
    for ax in axes[len(variable_names):]:
        ax.axis("off")
    fig.suptitle("Generated (blue) vs future real days (red)")
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def plot_joint_scenario_sets(generated, variable_names, output_dir, max_scenarios):
    saved = []
    x = np.arange(generated.shape[1])
    rows, cols = make_grid(len(variable_names))
    show_n = min(max_scenarios, generated.shape[0])
    for scenario_id in range(show_n):
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.8 * rows), sharex=True)
        axes = np.array(axes).reshape(-1)
        for var_idx, var_name in enumerate(variable_names):
            ax = axes[var_idx]
            ax.plot(x, generated[scenario_id, :, var_idx], color="#1f4e79", linewidth=1.8)
            ax.set_title(var_name)
            ax.grid(alpha=0.25)
        for ax in axes[len(variable_names):]:
            ax.axis("off")
        fig.suptitle(f"Joint scenario set {scenario_id}")
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"joint_scenario_{scenario_id}.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        saved.append(out_path)
    return saved


def main():
    parser = argparse.ArgumentParser(description="Joint unconditional generation for selected energy variables.")
    parser.add_argument("--config", type=str, default="base_unconditional_joint.yaml")
    parser.add_argument("--dataset_npz", type=str, required=True)
    parser.add_argument("--variables", type=str, default=None, help="Comma-separated variables; if omitted, use the order saved in dataset_npz")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--num_generated", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--gen_batch_size", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--modelfolder", type=str, default="")
    parser.add_argument("--distribution_loss", type=str, default="wasserstein", choices=["none", "wasserstein", "kl"])
    parser.add_argument("--distribution_loss_weight", type=float, default=0.1)
    parser.add_argument("--max_plot_generated", type=int, default=80)
    parser.add_argument("--max_plot_future", type=int, default=80)
    parser.add_argument("--max_joint_scenarios", type=int, default=10)
    args = parser.parse_args()

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")

    requested_variables = parse_variable_list(args.variables) if args.variables else None

    set_seed(args.seed)
    with open(os.path.join("config", args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs

    data, mask, day_index, variable_names, base_minutes, samples_per_day, node_id = load_joint_dataset(
        args.dataset_npz,
        expected_variables=requested_variables,
    )
    num_variables = len(variable_names)
    config["model"]["is_unconditional"] = 1
    config["model"]["num_sample_features"] = num_variables
    config["model"]["distribution_loss"] = args.distribution_loss
    config["model"]["distribution_loss_weight"] = args.distribution_loss_weight

    train_curves, future_curves, train_days, future_days, split_idx = split_train_future(data, day_index, args.train_ratio)
    train_norm, mean, std = normalize_by_train(train_curves)

    train_loader = DataLoader(
        JointDailyDataset(train_norm),
        batch_size=config["train"]["batch_size"],
        shuffle=True,
    )

    device = torch.device(args.device)
    model = CSDI_Forecasting(config, str(device), target_dim=num_variables).to(device)

    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    variable_tag = "_".join(variable_names)
    folder = os.path.join("save", f"joint_uncond_node_{node_id}_{variable_tag}_{current_time}")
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
        num_variables=num_variables,
        scaler=std,
        mean=mean,
        device=device,
        gen_batch_size=args.gen_batch_size,
    ).astype(np.float32)

    np.savez_compressed(
        os.path.join(folder, "generated_joint_scenarios.npz"),
        generated=generated,
        variable_names=np.array(variable_names),
        node_id=np.array(node_id),
        samples_per_day=np.array(samples_per_day),
        base_minutes=np.array(base_minutes),
        train_days=train_days,
        future_days=future_days,
        mean=mean,
        std=std,
    )
    save_generated_csv(generated, variable_names, os.path.join(folder, "generated_joint_scenarios.csv"))

    single_generated_plots = plot_single_variable_generated(
        generated,
        variable_names,
        folder,
        max_show=args.max_plot_generated,
    )
    single_compare_plots = plot_single_variable_generated_vs_future(
        generated,
        future_curves,
        variable_names,
        folder,
        max_show_generated=args.max_plot_generated,
        max_show_future=args.max_plot_future,
    )
    joint_generated_plot = os.path.join(folder, "generated_joint_panels.png")
    joint_compare_plot = os.path.join(folder, "generated_vs_future_joint_panels.png")
    plot_joint_panels(
        generated,
        variable_names,
        joint_generated_plot,
        title="Generated scenarios by variable",
        max_show=args.max_plot_generated,
    )
    plot_joint_generated_vs_future_panels(
        generated,
        future_curves,
        variable_names,
        joint_compare_plot,
        max_show_generated=args.max_plot_generated,
        max_show_future=args.max_plot_future,
    )
    joint_scenario_paths = plot_joint_scenario_sets(
        generated,
        variable_names,
        folder,
        max_scenarios=args.max_joint_scenarios,
    )

    summary = {
        "node_id": node_id,
        "dataset_npz": args.dataset_npz,
        "variable_order": variable_names,
        "num_variables": int(num_variables),
        "hyperparameters": {
            "variables": variable_names,
            "num_variables": int(num_variables),
            "train_ratio": float(args.train_ratio),
            "num_generated": int(args.num_generated),
            "distribution_loss": config["model"]["distribution_loss"],
            "distribution_loss_weight": float(config["model"]["distribution_loss_weight"]),
            "max_plot_generated": int(args.max_plot_generated),
            "max_plot_future": int(args.max_plot_future),
            "max_joint_scenarios": int(args.max_joint_scenarios),
        },
        "data_shape": list(data.shape),
        "train_days": int(len(train_days)),
        "future_days": int(len(future_days)),
        "split_index": int(split_idx),
        "train_date_range": [str(train_days[0]), str(train_days[-1])],
        "future_date_range": [str(future_days[0]), str(future_days[-1])] if len(future_days) > 0 else [],
        "samples_per_day": int(samples_per_day),
        "base_minutes": int(base_minutes),
        "output_files": {
            "model": os.path.join(folder, "model.pth"),
            "generated_npz": os.path.join(folder, "generated_joint_scenarios.npz"),
            "generated_csv": os.path.join(folder, "generated_joint_scenarios.csv"),
            "single_variable_generated_plots": single_generated_plots,
            "single_variable_generated_vs_future_plots": single_compare_plots,
            "joint_generated_plot": joint_generated_plot,
            "joint_generated_vs_future_plot": joint_compare_plot,
            "joint_scenario_examples": joint_scenario_paths,
        },
    }
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("saved_folder:", folder)
    print("variables:", ",".join(variable_names))
    print("train_days:", len(train_days), "future_days:", len(future_days))
    print("generated_shape:", generated.shape)
    print("saved:", os.path.join(folder, "summary.json"))


if __name__ == "__main__":
    main()
