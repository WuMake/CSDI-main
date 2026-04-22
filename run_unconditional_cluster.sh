#!/usr/bin/env bash
set -euo pipefail

# 风机额定发电功率上限（kW）：用于物理约束裁剪，避免不合理大值
RATED_POWER_KW=2500
# 风机最小发电功率下限（kW）：用于物理约束裁剪，避免负值
MIN_POWER_KW=0

# 覆盖判定方法（默认 mahalanobis）
# 可选: mahalanobis, center_radius, density_threshold, earth_mover
COVERAGE_METHOD="mahalanobis"

# 聚类方法（默认 kshape）
# 可选: kshape, kmeans
CLUSTER_METHOD="kshape"

# 训练时分布约束损失
# 可选: none, wasserstein, kl
DISTRIBUTION_LOSS="wasserstein"
DISTRIBUTION_LOSS_WEIGHT=0.1

# 训练历史长度（月）
TRAIN_MONTHS=6
# 生成场景数量（例如 200）
NUM_GENERATED=200
# 聚类中心数量
NUM_CLUSTERS=10
# 覆盖阈值分位（0.9 表示使用生成分布 90% 分位作为覆盖阈值）
COVERAGE_THRESHOLD_QUANTILE=0.9

# 日内采样点数（15min 采样对应 96）
SAMPLES_PER_DAY=96

python exe_unconditional_cluster_scenarios.py \
  --config base_unconditional_cluster.yaml \
  --csv_path data/P1ending_cleaned_en.csv \
  --value_col active_power_kw \
  --time_col date \
  --samples_per_day "${SAMPLES_PER_DAY}" \
  --train_months "${TRAIN_MONTHS}" \
  --num_generated "${NUM_GENERATED}" \
  --num_clusters "${NUM_CLUSTERS}" \
  --cluster_method "${CLUSTER_METHOD}" \
  --coverage_method "${COVERAGE_METHOD}" \
  --coverage_threshold_quantile "${COVERAGE_THRESHOLD_QUANTILE}" \
  --rated_power_kw "${RATED_POWER_KW}" \
  --min_power_kw "${MIN_POWER_KW}" \
  --distribution_loss "${DISTRIBUTION_LOSS}" \
  --distribution_loss_weight "${DISTRIBUTION_LOSS_WEIGHT}" \
  --plot_each_generated_nearest \
  --max_nearest_plots 200 \
  --device cpu
