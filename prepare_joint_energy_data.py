import argparse
import json
import os

import numpy as np
import pandas as pd


VARIABLE_FILES = {
    "net_load": "timeseries_net_load.csv",
    "wind": "timeseries_wind.csv",
    "pv": "timeseries_pv.csv",
    "price": "market_nodal_spot_prices.csv",
}
DEFAULT_VARIABLES = ["net_load", "wind", "pv", "price"]


def parse_variable_list(variables_text):
    variables = [item.strip() for item in variables_text.split(",") if item.strip()]
    if not variables:
        raise ValueError("variables cannot be empty")
    unknown = [item for item in variables if item not in VARIABLE_FILES]
    if unknown:
        raise ValueError(f"unsupported variables: {unknown}; supported variables are {list(VARIABLE_FILES)}")
    if len(set(variables)) != len(variables):
        raise ValueError("variables contain duplicates")
    return variables


def infer_base_minutes(timestamps):
    if isinstance(timestamps, pd.Series):
        ts_series = timestamps
    else:
        ts_series = pd.Series(timestamps)
    delta = ts_series.diff().dropna().dt.total_seconds().to_numpy() / 60.0
    delta = delta[delta > 0]
    if len(delta) == 0:
        raise ValueError("cannot infer base interval from timestamps")
    return int(round(np.median(delta)))


def load_single_variable_frame(csv_path, node_id, variable_name, time_col="Unnamed: 0"):
    frame = pd.read_csv(csv_path)
    if time_col not in frame.columns:
        raise ValueError(f"time column '{time_col}' not found in {csv_path}")
    if node_id not in frame.columns:
        raise ValueError(f"node '{node_id}' not found in {csv_path}")

    frame = frame[[time_col, node_id]].copy()
    frame = frame.rename(columns={time_col: "timestamp", node_id: variable_name})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    frame = frame.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return frame


def align_joint_frame(data_dir, node_id, variable_order):
    merged = None
    missing_report = {}
    raw_time_ranges = {}

    for variable_name in variable_order:
        path = os.path.join(data_dir, VARIABLE_FILES[variable_name])
        frame = load_single_variable_frame(path, node_id=node_id, variable_name=variable_name)
        missing_report[variable_name] = int(frame[variable_name].isna().sum())
        raw_time_ranges[variable_name] = {
            "start": str(frame["timestamp"].min()),
            "end": str(frame["timestamp"].max()),
            "rows": int(len(frame)),
        }
        merged = frame if merged is None else merged.merge(frame, on="timestamp", how="inner")

    merged = merged.sort_values("timestamp").reset_index(drop=True)
    merged[variable_order] = merged[variable_order].interpolate(method="linear", limit_direction="both").ffill().bfill()
    return merged, missing_report, raw_time_ranges


def build_daily_tensor(frame, variable_order, min_valid_ratio):
    frame = frame.copy()
    base_minutes = infer_base_minutes(frame["timestamp"])
    samples_per_day = int(round(24 * 60 / base_minutes))
    if samples_per_day <= 0:
        raise ValueError("samples_per_day must be positive")

    minute_of_day = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
    frame["slot"] = (minute_of_day // base_minutes).astype(int).clip(lower=0, upper=samples_per_day - 1)
    frame["day"] = frame["timestamp"].dt.floor("D")

    daily_values = []
    daily_masks = []
    day_index = []

    for day, group in frame.groupby("day"):
        pivot = group.pivot_table(index="slot", values=variable_order, aggfunc="mean").reindex(np.arange(samples_per_day)).sort_index()
        valid_ratio = float(pivot.notna().all(axis=1).mean())
        if valid_ratio < min_valid_ratio:
            continue
        pivot = pivot.interpolate(limit_direction="both").ffill().bfill()
        if pivot.isna().any().any():
            continue
        daily_values.append(pivot[variable_order].to_numpy(dtype=np.float32))
        daily_masks.append(np.ones_like(daily_values[-1], dtype=np.float32))
        day_index.append(day)

    if not daily_values:
        raise ValueError("no daily samples remained after filtering")

    values = np.stack(daily_values, axis=0)
    masks = np.stack(daily_masks, axis=0)
    days = np.array([d.strftime("%Y-%m-%d") for d in day_index])
    return values, masks, days, base_minutes, samples_per_day


def save_outputs(output_prefix, values, masks, days, base_minutes, samples_per_day, node_id, variable_order, metadata):
    np.savez_compressed(
        output_prefix + ".npz",
        data=values,
        mask=masks,
        day_index=days,
        variable_names=np.array(variable_order),
        node_id=np.array(node_id),
        base_minutes=np.array(base_minutes),
        samples_per_day=np.array(samples_per_day),
    )
    with open(output_prefix + "_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="Prepare node-wise joint daily data for selected energy variables.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--node_id", type=str, required=True, help="Node column name, e.g. '1'")
    parser.add_argument("--variables", type=str, default=",".join(DEFAULT_VARIABLES), help="Comma-separated variables, e.g. net_load,wind,pv,price")
    parser.add_argument("--output_dir", type=str, default="data/processed_joint")
    parser.add_argument("--output_name", type=str, default=None)
    parser.add_argument("--min_valid_ratio", type=float, default=0.95)
    args = parser.parse_args()

    variable_order = parse_variable_list(args.variables)
    os.makedirs(args.output_dir, exist_ok=True)
    default_name = f"joint_node_{args.node_id}_{'_'.join(variable_order)}"
    output_name = args.output_name or default_name
    output_prefix = os.path.join(args.output_dir, output_name)

    joint_frame, missing_report, raw_time_ranges = align_joint_frame(
        args.data_dir,
        node_id=args.node_id,
        variable_order=variable_order,
    )
    values, masks, days, base_minutes, samples_per_day = build_daily_tensor(
        joint_frame,
        variable_order=variable_order,
        min_valid_ratio=args.min_valid_ratio,
    )

    metadata = {
        "node_id": args.node_id,
        "variable_order": variable_order,
        "num_days": int(values.shape[0]),
        "samples_per_day": int(samples_per_day),
        "num_variables": int(values.shape[2]),
        "base_minutes": int(base_minutes),
        "date_start": str(days[0]),
        "date_end": str(days[-1]),
        "raw_missing_before_fill": missing_report,
        "raw_time_ranges": raw_time_ranges,
        "processing": [
            "Read one node column from each selected variable file and rename the timestamp column to timestamp.",
            "Inner-join the selected variables on timestamp so every training sample is temporally aligned.",
            "Apply linear interpolation plus forward/backward fill after joining to repair small gaps.",
            "Split the aligned time series into daily samples using the inferred base interval.",
            "Filter out days whose fully-observed ratio is below min_valid_ratio.",
            "Save the tensor as data with shape (num_days, samples_per_day, num_variables).",
        ],
        "hyperparameters": {
            "variables": variable_order,
            "num_variables": int(len(variable_order)),
            "min_valid_ratio": float(args.min_valid_ratio),
        },
        "output_files": {
            "npz": output_prefix + ".npz",
            "metadata_json": output_prefix + "_metadata.json",
        },
    }
    save_outputs(
        output_prefix,
        values,
        masks,
        days,
        base_minutes,
        samples_per_day,
        args.node_id,
        variable_order,
        metadata,
    )

    print("saved_npz:", output_prefix + ".npz")
    print("saved_metadata:", output_prefix + "_metadata.json")
    print("variables:", ",".join(variable_order))
    print("data_shape:", values.shape)
    print("date_range:", days[0], "to", days[-1])


if __name__ == "__main__":
    main()
