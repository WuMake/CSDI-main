param(
  [Parameter(Mandatory = $true)]
  [string]$NODE_ID,
  [string]$VARIABLES = "net_load,wind,pv,price",
  [string]$DATA_DIR = "data",
  [string]$OUTPUT_DIR = "data/processed_joint",
  [double]$MIN_VALID_RATIO = 0.95,
  [string]$OUTPUT_NAME = ""
)

Set-Location -LiteralPath $PSScriptRoot

$variableTag = ($VARIABLES -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }) -join "_"
if ([string]::IsNullOrWhiteSpace($variableTag)) {
  throw "VARIABLES cannot be empty."
}

if ([string]::IsNullOrWhiteSpace($OUTPUT_NAME)) {
  $OUTPUT_NAME = "joint_node_${NODE_ID}_${variableTag}"
}

$resolvedDataDir = if ([System.IO.Path]::IsPathRooted($DATA_DIR)) { $DATA_DIR } else { Join-Path $PSScriptRoot $DATA_DIR }
$resolvedOutputDir = if ([System.IO.Path]::IsPathRooted($OUTPUT_DIR)) { $OUTPUT_DIR } else { Join-Path $PSScriptRoot $OUTPUT_DIR }

$argsList = @(
  "prepare_joint_energy_data.py",
  "--node_id", "$NODE_ID",
  "--variables", "$VARIABLES",
  "--data_dir", "$resolvedDataDir",
  "--output_dir", "$resolvedOutputDir",
  "--output_name", "$OUTPUT_NAME",
  "--min_valid_ratio", "$MIN_VALID_RATIO"
)

python @argsList
