param(
  [Parameter(Mandatory = $true)]
  [string]$NODE_ID,
  [string]$VARIABLES = "net_load,wind,pv,price",
  [string]$GENERATED_NPZ = "",
  [string]$SAVE_DIR = "save",
  [string]$RUN_FOLDER = "",
  [string]$CLUSTER_METHOD = "kshape",
  [int]$NUM_CLUSTERS = 10,
  [int]$MAX_KMEANS_ITER = 100,
  [int]$SEED = 1,
  [string]$OUTPUT_DIR = "",
  [int]$MAX_EXAMPLES_PER_CLUSTER = 2
)

Set-Location -LiteralPath $PSScriptRoot

$variableTag = ($VARIABLES -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }) -join "_"
if ([string]::IsNullOrWhiteSpace($variableTag)) {
  throw "VARIABLES cannot be empty."
}

$resolvedSaveDir = if ([System.IO.Path]::IsPathRooted($SAVE_DIR)) { $SAVE_DIR } else { Join-Path $PSScriptRoot $SAVE_DIR }

if ([string]::IsNullOrWhiteSpace($GENERATED_NPZ)) {
  if (-not [string]::IsNullOrWhiteSpace($RUN_FOLDER)) {
    $resolvedRunFolder = if ([System.IO.Path]::IsPathRooted($RUN_FOLDER)) { $RUN_FOLDER } else { Join-Path $resolvedSaveDir $RUN_FOLDER }
  }
  else {
    $pattern = "joint_uncond_node_${NODE_ID}_${variableTag}_*"
    $candidateDirs = Get-ChildItem -Path $resolvedSaveDir -Directory | Where-Object { $_.Name -like $pattern } | Sort-Object LastWriteTime -Descending
    if ($candidateDirs.Count -eq 0) {
      throw "No generated run folder found for node $NODE_ID and variables $VARIABLES under $resolvedSaveDir"
    }
    $resolvedRunFolder = $candidateDirs[0].FullName
  }
  $GENERATED_NPZ = Join-Path $resolvedRunFolder "generated_joint_scenarios.npz"
}
elseif (-not [System.IO.Path]::IsPathRooted($GENERATED_NPZ)) {
  $GENERATED_NPZ = Join-Path $PSScriptRoot $GENERATED_NPZ
}

if (-not (Test-Path $GENERATED_NPZ)) {
  throw "GENERATED_NPZ not found: $GENERATED_NPZ"
}

$argsList = @(
  "cluster_joint_generated_scenarios.py",
  "--generated_npz", "$GENERATED_NPZ",
  "--cluster_method", "$CLUSTER_METHOD",
  "--num_clusters", "$NUM_CLUSTERS",
  "--max_kmeans_iter", "$MAX_KMEANS_ITER",
  "--seed", "$SEED",
  "--max_examples_per_cluster", "$MAX_EXAMPLES_PER_CLUSTER"
)

if (-not [string]::IsNullOrWhiteSpace($OUTPUT_DIR)) {
  $resolvedOutputDir = if ([System.IO.Path]::IsPathRooted($OUTPUT_DIR)) { $OUTPUT_DIR } else { Join-Path $PSScriptRoot $OUTPUT_DIR }
  $argsList += @("--output_dir", "$resolvedOutputDir")
}

python @argsList
