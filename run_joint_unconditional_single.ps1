param(
  [Parameter(Mandatory = $true)]
  [string]$NODE_ID,
  [string]$VARIABLES = "net_load,wind,pv,price",
  [string]$DATASET_NPZ = "",
  [string]$PROCESSED_DIR = "data/processed_joint",
  [string]$CONFIG = "base_unconditional_joint.yaml",
  [double]$TRAIN_RATIO = 0.8,
  [int]$NUM_GENERATED = 200,
  [int]$SEED = 1,
  [string]$DEVICE = "cpu",
  [int]$GEN_BATCH_SIZE = 50,
  [int]$BATCH_SIZE = 16,
  [int]$EPOCHS = 100,
  [string]$MODEL_FOLDER = "",
  [string]$DISTRIBUTION_LOSS = "wasserstein",
  [double]$DISTRIBUTION_LOSS_WEIGHT = 0.1,
  [int]$MAX_PLOT_GENERATED = 80,
  [int]$MAX_PLOT_FUTURE = 80,
  [int]$MAX_JOINT_SCENARIOS = 10
)

Set-Location -LiteralPath $PSScriptRoot

$variableTag = ($VARIABLES -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }) -join "_"
if ([string]::IsNullOrWhiteSpace($variableTag)) {
  throw "VARIABLES cannot be empty."
}

$resolvedProcessedDir = if ([System.IO.Path]::IsPathRooted($PROCESSED_DIR)) { $PROCESSED_DIR } else { Join-Path $PSScriptRoot $PROCESSED_DIR }
$resolvedConfig = if ([System.IO.Path]::IsPathRooted($CONFIG)) { $CONFIG } else { Join-Path $PSScriptRoot "config\$CONFIG" }

if ([string]::IsNullOrWhiteSpace($DATASET_NPZ)) {
  $DATASET_NPZ = Join-Path $resolvedProcessedDir "joint_node_${NODE_ID}_${variableTag}.npz"
} elseif (-not [System.IO.Path]::IsPathRooted($DATASET_NPZ)) {
  $DATASET_NPZ = Join-Path $PSScriptRoot $DATASET_NPZ
}

if (-not (Test-Path $DATASET_NPZ)) {
  throw "DATASET_NPZ not found: $DATASET_NPZ"
}

$argsList = @(
  "exe_joint_unconditional_scenarios.py",
  "--config", "$resolvedConfig",
  "--dataset_npz", "$DATASET_NPZ",
  "--variables", "$VARIABLES",
  "--train_ratio", "$TRAIN_RATIO",
  "--num_generated", "$NUM_GENERATED",
  "--seed", "$SEED",
  "--device", "$DEVICE",
  "--gen_batch_size", "$GEN_BATCH_SIZE",
  "--batch_size", "$BATCH_SIZE",
  "--epochs", "$EPOCHS",
  "--distribution_loss", "$DISTRIBUTION_LOSS",
  "--distribution_loss_weight", "$DISTRIBUTION_LOSS_WEIGHT",
  "--max_plot_generated", "$MAX_PLOT_GENERATED",
  "--max_plot_future", "$MAX_PLOT_FUTURE",
  "--max_joint_scenarios", "$MAX_JOINT_SCENARIOS"
)

if (-not [string]::IsNullOrWhiteSpace($MODEL_FOLDER)) {
  $argsList += @("--modelfolder", "$MODEL_FOLDER")
}

python @argsList
