import argparse
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_grid(num_items):
    cols = min(2, num_items)
    rows = int(math.ceil(num_items / cols))
    return rows, cols


def rmse_distance_matrix(a, b):
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.mean(diff * diff, axis=2))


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
    x_shape = z_normalize_rows(x)
    _, labels, inertia = kmeans_numpy(x_shape, n_clusters, max_iter=max_iter, seed=seed)
    centers_real = np.zeros((n_clusters, x.shape[1]), dtype=np.float64)
    for c in range(n_clusters):
        members = x[labels == c]
        if len(members) == 0:
            centers_real[c] = x[np.random.randint(0, len(x))]
        else:
            centers_real[c] = members.mean(axis=0)
    return centers_real, labels, inertia


def cluster_generated(generated_flat, method, num_clusters, max_iter, seed):
    method = method.lower()
    if method == "kmeans":
        return (*kmeans_numpy(generated_flat, num_clusters, max_iter=max_iter, seed=seed), method)
    if method == "kshape":
        return (*kshape_like_numpy(generated_flat, num_clusters, max_iter=max_iter, seed=seed), method)
    raise ValueError("cluster_method must be one of: kshape, kmeans")


def load_generated_bundle(npz_path):
    bundle = np.load(npz_path, allow_pickle=True)
    generated = bundle["generated"].astype(np.float32)
    variable_names = bundle["variable_names"].tolist()
    node_id = str(bundle["node_id"])
    samples_per_day = int(bundle["samples_per_day"])
    base_minutes = int(bundle["base_minutes"])
    return generated, variable_names, node_id, samples_per_day, base_minutes


def save_cluster_assignments(labels, output_csv):
    df = pd.DataFrame(
        {
            "scenario_id": np.arange(len(labels), dtype=np.int64),
            "cluster_id": labels.astype(np.int64),
        }
    )
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def save_cluster_centers_csv(centers, variable_names, output_csv):
    rows = []
    for cluster_id in range(centers.shape[0]):
        for step in range(centers.shape[1]):
            row = {"cluster_id": cluster_id, "step": step}
            for var_idx, var_name in enumerate(variable_names):
                row[var_name] = float(centers[cluster_id, step, var_idx])
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")


def plot_cluster_centers_per_variable(centers, variable_names, output_dir):
    saved = {}
    x = np.arange(centers.shape[1])
    for var_idx, var_name in enumerate(variable_names):
        fig, ax = plt.subplots(figsize=(12, 4))
        for cluster_id in range(centers.shape[0]):
            ax.plot(x, centers[cluster_id, :, var_idx], linewidth=2.0, label=f"cluster {cluster_id}")
        ax.set_title(f"Cluster centers: {var_name}")
        ax.set_xlabel("intraday step")
        ax.set_ylabel(var_name)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"cluster_centers_{var_name}.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        saved[var_name] = out_path
    return saved


def plot_cluster_centers_joint_panels(centers, variable_names, output_png):
    rows, cols = make_grid(len(variable_names))
    x = np.arange(centers.shape[1])
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.8 * rows), sharex=True)
    axes = np.array(axes).reshape(-1)
    for var_idx, var_name in enumerate(variable_names):
        ax = axes[var_idx]
        for cluster_id in range(centers.shape[0]):
            ax.plot(x, centers[cluster_id, :, var_idx], linewidth=2.0, label=f"cluster {cluster_id}")
        ax.set_title(var_name)
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in axes[len(variable_names):]:
        ax.axis("off")
    fig.suptitle("Cluster centers by variable")
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def plot_cluster_scenario_examples(generated, labels, variable_names, output_dir, max_examples_per_cluster):
    saved = []
    x = np.arange(generated.shape[1])
    rows, cols = make_grid(len(variable_names))
    for cluster_id in np.unique(labels):
        member_idx = np.where(labels == cluster_id)[0][:max_examples_per_cluster]
        for scenario_id in member_idx:
            fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.8 * rows), sharex=True)
            axes = np.array(axes).reshape(-1)
            for var_idx, var_name in enumerate(variable_names):
                ax = axes[var_idx]
                ax.plot(x, generated[scenario_id, :, var_idx], color="#1f4e79", linewidth=1.8)
                ax.set_title(var_name)
                ax.grid(alpha=0.25)
            for ax in axes[len(variable_names):]:
                ax.axis("off")
            fig.suptitle(f"Cluster {cluster_id} example scenario {scenario_id}")
            fig.tight_layout()
            out_path = os.path.join(output_dir, f"cluster_{cluster_id}_scenario_{scenario_id}.png")
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            saved.append(out_path)
    return saved


def main():
    parser = argparse.ArgumentParser(description="Cluster generated joint scenarios with configurable method and cluster count.")
    parser.add_argument("--generated_npz", type=str, required=True, help="Path to generated_joint_scenarios.npz")
    parser.add_argument("--cluster_method", type=str, default="kshape", choices=["kshape", "kmeans"])
    parser.add_argument("--num_clusters", type=int, default=10)
    parser.add_argument("--max_kmeans_iter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default=None, help="Default: alongside generated_npz in a cluster_<method>_<k> subfolder")
    parser.add_argument("--max_examples_per_cluster", type=int, default=2)
    args = parser.parse_args()

    generated_npz = os.path.abspath(args.generated_npz)
    generated, variable_names, node_id, samples_per_day, base_minutes = load_generated_bundle(generated_npz)
    generated_flat = generated.reshape(generated.shape[0], -1)

    centers_flat, labels, inertia, cluster_method = cluster_generated(
        generated_flat=generated_flat,
        method=args.cluster_method,
        num_clusters=args.num_clusters,
        max_iter=args.max_kmeans_iter,
        seed=args.seed,
    )
    centers = centers_flat.reshape(args.num_clusters, generated.shape[1], generated.shape[2]).astype(np.float32)

    if args.output_dir is None:
        base_dir = os.path.dirname(generated_npz)
        output_dir = os.path.join(base_dir, f"cluster_{cluster_method}_{args.num_clusters}")
    else:
        output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    assignments_csv = os.path.join(output_dir, "cluster_assignments.csv")
    centers_csv = os.path.join(output_dir, "cluster_centers.csv")
    centers_npz = os.path.join(output_dir, "cluster_centers.npz")
    summary_json = os.path.join(output_dir, "summary.json")

    save_cluster_assignments(labels, assignments_csv)
    save_cluster_centers_csv(centers, variable_names, centers_csv)
    np.savez_compressed(
        centers_npz,
        cluster_centers=centers,
        cluster_labels=labels,
        variable_names=np.array(variable_names),
        node_id=np.array(node_id),
        samples_per_day=np.array(samples_per_day),
        base_minutes=np.array(base_minutes),
    )

    single_center_plots = plot_cluster_centers_per_variable(centers, variable_names, output_dir)
    joint_center_plot = os.path.join(output_dir, "cluster_centers_joint_panels.png")
    plot_cluster_centers_joint_panels(centers, variable_names, joint_center_plot)
    example_plots = plot_cluster_scenario_examples(
        generated,
        labels,
        variable_names,
        output_dir,
        max_examples_per_cluster=args.max_examples_per_cluster,
    )

    cluster_sizes = {
        int(cluster_id): int((labels == cluster_id).sum())
        for cluster_id in range(args.num_clusters)
    }
    summary = {
        "generated_npz": generated_npz,
        "node_id": node_id,
        "variable_order": variable_names,
        "num_variables": int(len(variable_names)),
        "generated_shape": list(generated.shape),
        "cluster_method": cluster_method,
        "num_clusters": int(args.num_clusters),
        "max_kmeans_iter": int(args.max_kmeans_iter),
        "seed": int(args.seed),
        "kmeans_inertia": float(inertia),
        "cluster_sizes": cluster_sizes,
        "output_files": {
            "cluster_assignments_csv": assignments_csv,
            "cluster_centers_csv": centers_csv,
            "cluster_centers_npz": centers_npz,
            "single_variable_center_plots": single_center_plots,
            "joint_center_plot": joint_center_plot,
            "cluster_example_plots": example_plots,
        },
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("saved_cluster_dir:", output_dir)
    print("cluster_method:", cluster_method)
    print("num_clusters:", args.num_clusters)
    print("saved:", summary_json)


if __name__ == "__main__":
    main()
