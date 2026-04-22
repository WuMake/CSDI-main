import argparse
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_outputs(result_path):
    with open(result_path, "rb") as f:
        (
            generated_samples,  # (B, nsample, L, K)
            target,             # (B, L, K)
            eval_points,        # (B, L, K), forecast region mask
            observed_points,    # (B, L, K), observed mask
            observed_time,      # (B, L)
            scaler,
            mean_scaler,
        ) = pickle.load(f)
    generated_samples = _to_numpy(generated_samples)
    target = _to_numpy(target)
    eval_points = _to_numpy(eval_points)
    observed_points = _to_numpy(observed_points)
    observed_time = _to_numpy(observed_time)
    scaler = _to_numpy(scaler).reshape(-1)
    mean_scaler = _to_numpy(mean_scaler).reshape(-1)
    return generated_samples, target, eval_points, observed_points, observed_time, scaler, mean_scaler


def denormalize(x, scaler, mean_scaler, feature_idx):
    return x * scaler[feature_idx] + mean_scaler[feature_idx]


def plot_single_case(
    generated_samples,
    target,
    eval_points,
    observed_points,
    scaler,
    mean_scaler,
    case_idx,
    feature_idx,
    max_paths,
    save_path,
):
    pred = generated_samples[case_idx, :, :, feature_idx]          # (nsample, L)
    y_true = target[case_idx, :, feature_idx]                      # (L,)
    pred_mask = eval_points[case_idx, :, feature_idx] > 0.5        # (L,)
    obs_mask = observed_points[case_idx, :, feature_idx] > 0.5     # (L,)
    x = np.arange(y_true.shape[0])

    pred_dn = denormalize(pred, scaler, mean_scaler, feature_idx)
    y_true_dn = denormalize(y_true, scaler, mean_scaler, feature_idx)
    q10 = np.quantile(pred_dn, 0.10, axis=0)
    q50 = np.quantile(pred_dn, 0.50, axis=0)
    q90 = np.quantile(pred_dn, 0.90, axis=0)

    plt.figure(figsize=(12, 5))
    hist_mask = np.logical_and(obs_mask, np.logical_not(pred_mask))
    plt.plot(x[hist_mask], y_true_dn[hist_mask], color="black", linewidth=2.0, label="history (observed)")
    if pred_mask.any():
        for i in range(min(max_paths, pred_dn.shape[0])):
            plt.plot(x[pred_mask], pred_dn[i, pred_mask], color="#4c72b0", alpha=0.12, linewidth=1.0)
        plt.fill_between(
            x[pred_mask], q10[pred_mask], q90[pred_mask], color="#4c72b0", alpha=0.25, label="P10-P90"
        )
        plt.plot(x[pred_mask], q50[pred_mask], color="#1f4e79", linewidth=2.0, label="scenario median")
        plt.plot(x[pred_mask], y_true_dn[pred_mask], color="#d62728", linewidth=2.0, linestyle="--", label="future truth")

    plt.title(f"Case {case_idx} scenario generation")
    plt.xlabel("Day index in window")
    plt.ylabel("active_power_kw")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_aggregate_band(
    generated_samples,
    target,
    eval_points,
    scaler,
    mean_scaler,
    feature_idx,
    save_path,
):
    pred = generated_samples[:, :, :, feature_idx]    # (B, nsample, L)
    y_true = target[:, :, feature_idx]                # (B, L)
    pred_mask = eval_points[:, :, feature_idx] > 0.5  # (B, L)
    pred_dn = denormalize(pred, scaler, mean_scaler, feature_idx)
    y_true_dn = denormalize(y_true, scaler, mean_scaler, feature_idx)

    L = pred_dn.shape[2]
    q10, q50, q90, truth = [], [], [], []
    for t in range(L):
        vals = pred_dn[:, :, t][pred_mask[:, t]]
        real = y_true_dn[:, t][pred_mask[:, t]]
        if vals.size == 0:
            q10.append(np.nan)
            q50.append(np.nan)
            q90.append(np.nan)
            truth.append(np.nan)
            continue
        q10.append(np.quantile(vals, 0.10))
        q50.append(np.quantile(vals, 0.50))
        q90.append(np.quantile(vals, 0.90))
        truth.append(np.mean(real))

    x = np.arange(L)
    q10 = np.array(q10)
    q50 = np.array(q50)
    q90 = np.array(q90)
    truth = np.array(truth)

    valid = ~np.isnan(q50)
    plt.figure(figsize=(10, 5))
    plt.fill_between(x[valid], q10[valid], q90[valid], alpha=0.25, color="#55a868", label="P10-P90 over all cases")
    plt.plot(x[valid], q50[valid], color="#2c7a2c", linewidth=2.0, label="median over all scenarios")
    plt.plot(x[valid], truth[valid], color="#c44e52", linestyle="--", linewidth=2.0, label="mean true future")
    plt.title("Aggregate uncertainty by forecast horizon")
    plt.xlabel("Forecast day step")
    plt.ylabel("active_power_kw")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize CSDI forecasting scenarios")
    parser.add_argument("--result_path", type=str, required=True, help="Path to generated_outputs_nsample*.pk")
    parser.add_argument("--save_dir", type=str, default="", help="Directory for plots (default: same folder as result)")
    parser.add_argument("--case_idx", type=int, default=0, help="Which test window to visualize")
    parser.add_argument("--feature_idx", type=int, default=0, help="Feature index (0 for active_power_kw)")
    parser.add_argument("--max_paths", type=int, default=30, help="Max sampled scenario lines in single-case plot")
    args = parser.parse_args()

    (
        generated_samples,
        target,
        eval_points,
        observed_points,
        _,
        scaler,
        mean_scaler,
    ) = load_outputs(args.result_path)

    B = generated_samples.shape[0]
    if B == 0:
        raise ValueError("no generated samples found in result file")
    case_idx = int(np.clip(args.case_idx, 0, B - 1))

    save_dir = args.save_dir if args.save_dir else os.path.dirname(args.result_path)
    os.makedirs(save_dir, exist_ok=True)
    single_path = os.path.join(save_dir, f"scenario_case_{case_idx}.png")
    aggregate_path = os.path.join(save_dir, "scenario_aggregate_band.png")

    plot_single_case(
        generated_samples,
        target,
        eval_points,
        observed_points,
        scaler,
        mean_scaler,
        case_idx=case_idx,
        feature_idx=args.feature_idx,
        max_paths=args.max_paths,
        save_path=single_path,
    )
    plot_aggregate_band(
        generated_samples,
        target,
        eval_points,
        scaler,
        mean_scaler,
        feature_idx=args.feature_idx,
        save_path=aggregate_path,
    )
    print("saved:", single_path)
    print("saved:", aggregate_path)


if __name__ == "__main__":
    main()
