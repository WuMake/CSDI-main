param(
  [string]$NODE_IDS = "1,2,3,4,5,6,7,8,9,10",
  [string]$VARIABLES = "net_load,wind,pv,price",
  [string]$DATA_DIR = "data",
  [string]$PROCESSED_DIR = "data/processed_joint",
  [string]$CONFIG = "base_unconditional_joint.yaml",
  [double]$MIN_VALID_RATIO = 0.95,
  [double]$TRAIN_RATIO = 0.8,
  [int]$NUM_GENERATED = 200,
  [int]$SEED = 1,
  [string]$DEVICE = "cpu",
  [int]$GEN_BATCH_SIZE = 50,
  [int]$BATCH_SIZE = 16,
  [int]$EPOCHS = 100,
  [string]$DISTRIBUTION_LOSS = "wasserstein",
  [double]$DISTRIBUTION_LOSS_WEIGHT = 0.1,
  [int]$MAX_PLOT_GENERATED = 80,
  [int]$MAX_PLOT_FUTURE = 80,
  [int]$MAX_JOINT_SCENARIOS = 10,
  [switch]$SKIP_PREPARE,
  [switch]$STOP_ON_ERROR
)

Set-Location -LiteralPath $PSScriptRoot

$nodeList = $NODE_IDS -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
if ($nodeList.Count -eq 0) {
  throw "NODE_IDS cannot be empty."
}

foreach ($nodeId in $nodeList) {
  Write-Host "=================================================="
  Write-Host "Processing node: $nodeId"
  Write-Host "Variables: $VARIABLES"

  try {
    if (-not $SKIP_PREPARE) {
      & powershell -ExecutionPolicy Bypass -File ".\run_prepare_joint_energy.ps1" `
        -NODE_ID $nodeId `
        -VARIABLES $VARIABLES `
        -DATA_DIR $DATA_DIR `
        -OUTPUT_DIR $PROCESSED_DIR `
        -MIN_VALID_RATIO $MIN_VALID_RATIO

      if ($LASTEXITCODE -ne 0) {
        throw "prepare step failed for node $nodeId"
      }
    }

    & powershell -ExecutionPolicy Bypass -File ".\run_joint_unconditional_single.ps1" `
      -NODE_ID $nodeId `
      -VARIABLES $VARIABLES `
      -PROCESSED_DIR $PROCESSED_DIR `
      -CONFIG $CONFIG `
      -TRAIN_RATIO $TRAIN_RATIO `
      -NUM_GENERATED $NUM_GENERATED `
      -SEED $SEED `
      -DEVICE $DEVICE `
      -GEN_BATCH_SIZE $GEN_BATCH_SIZE `
      -BATCH_SIZE $BATCH_SIZE `
      -EPOCHS $EPOCHS `
      -DISTRIBUTION_LOSS $DISTRIBUTION_LOSS `
      -DISTRIBUTION_LOSS_WEIGHT $DISTRIBUTION_LOSS_WEIGHT `
      -MAX_PLOT_GENERATED $MAX_PLOT_GENERATED `
      -MAX_PLOT_FUTURE $MAX_PLOT_FUTURE `
      -MAX_JOINT_SCENARIOS $MAX_JOINT_SCENARIOS

    if ($LASTEXITCODE -ne 0) {
      throw "training step failed for node $nodeId"
    }

    Write-Host "Node $nodeId finished successfully."
  }
  catch {
    Write-Warning $_
    if ($STOP_ON_ERROR) {
      throw
    }
  }
}
