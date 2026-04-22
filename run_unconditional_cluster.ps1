param(
  [double]$RATED_POWER_KW = 2500,
  [double]$MIN_POWER_KW = 0,
  [string]$COVERAGE_METHOD = "mahalanobis",
  [string]$CLUSTER_METHOD = "kshape",
  [string]$DISTRIBUTION_LOSS = "wasserstein",
  [double]$DISTRIBUTION_LOSS_WEIGHT = 0.1,
  [int]$TRAIN_MONTHS = 6,
  [int]$NUM_GENERATED = 200,
  [int]$NUM_CLUSTERS = 10,
  [double]$COVERAGE_THRESHOLD_QUANTILE = 0.9,
  [int]$SAMPLES_PER_DAY = 96,
  [string]$DEVICE = "cpu"
)

if ($SAMPLES_PER_DAY -le 0) {
  throw "SAMPLES_PER_DAY must be > 0."
}
if ($MIN_POWER_KW -ge $RATED_POWER_KW) {
  throw "MIN_POWER_KW must be smaller than RATED_POWER_KW."
}

# Rated turbine power upper bound (kW): enforce physical maximum
# Minimum power lower bound (kW): enforce non-negative generation
# Coverage method (default: mahalanobis)
# Options: mahalanobis, center_radius, density_threshold, earth_mover
# Clustering method (default: kshape)
# Options: kshape, kmeans
# Distribution regularization in training objective
# Options: none, wasserstein, kl
# Number of training months
# Number of generated scenarios
# Number of cluster centers
# Coverage threshold quantile (0.9 = 90th percentile)
# Intraday points per day (96 for 15-min data)

$argsList = @(
  "exe_unconditional_cluster_scenarios.py",
  "--config", "base_unconditional_cluster.yaml",
  "--csv_path", "data/P1ending_cleaned_en.csv",
  "--value_col", "active_power_kw",
  "--time_col", "date",
  "--samples_per_day", "$SAMPLES_PER_DAY",
  "--train_months", "$TRAIN_MONTHS",
  "--num_generated", "$NUM_GENERATED",
  "--num_clusters", "$NUM_CLUSTERS",
  "--cluster_method", "$CLUSTER_METHOD",
  "--coverage_method", "$COVERAGE_METHOD",
  "--coverage_threshold_quantile", "$COVERAGE_THRESHOLD_QUANTILE",
  "--rated_power_kw", "$RATED_POWER_KW",
  "--min_power_kw", "$MIN_POWER_KW",
  "--distribution_loss", "$DISTRIBUTION_LOSS",
  "--distribution_loss_weight", "$DISTRIBUTION_LOSS_WEIGHT",
  "--plot_each_generated_nearest",
  "--max_nearest_plots", "200",
  "--device", "$DEVICE"
)

python @argsList
