param(
  [string]$NODE_IDS = "1,2,3,4,5,6,7,8,9,10",
  [string]$VARIABLES = "net_load,wind,pv,price",
  [string]$SAVE_DIR = "save",
  [string]$CLUSTER_METHOD = "kshape",
  [int]$NUM_CLUSTERS = 10,
  [int]$MAX_KMEANS_ITER = 100,
  [int]$SEED = 1,
  [int]$MAX_EXAMPLES_PER_CLUSTER = 2,
  [switch]$STOP_ON_ERROR
)

Set-Location -LiteralPath $PSScriptRoot

$nodeList = $NODE_IDS -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
if ($nodeList.Count -eq 0) {
  throw "NODE_IDS cannot be empty."
}

foreach ($nodeId in $nodeList) {
  Write-Host "=================================================="
  Write-Host "Clustering node: $nodeId"
  Write-Host "Variables: $VARIABLES"

  try {
    & powershell -ExecutionPolicy Bypass -File ".\run_joint_cluster_single.ps1" `
      -NODE_ID $nodeId `
      -VARIABLES $VARIABLES `
      -SAVE_DIR $SAVE_DIR `
      -CLUSTER_METHOD $CLUSTER_METHOD `
      -NUM_CLUSTERS $NUM_CLUSTERS `
      -MAX_KMEANS_ITER $MAX_KMEANS_ITER `
      -SEED $SEED `
      -MAX_EXAMPLES_PER_CLUSTER $MAX_EXAMPLES_PER_CLUSTER

    if ($LASTEXITCODE -ne 0) {
      throw "clustering step failed for node $nodeId"
    }

    Write-Host "Node $nodeId clustering finished successfully."
  }
  catch {
    Write-Warning $_
    if ($STOP_ON_ERROR) {
      throw
    }
  }
}
