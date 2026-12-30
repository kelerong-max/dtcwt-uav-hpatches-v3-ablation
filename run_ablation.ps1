param(
  [Parameter(Mandatory=$true)][string]$Data,
  [int]$Epochs = 20,
  [string]$OutputRoot = "ablation_results"
)
$configs = Get-Content "$PSScriptRoot/ablation_configs.json" | ConvertFrom-Json
foreach($c in $configs){
  $dir = Join-Path $OutputRoot $c.name
  New-Item -ItemType Directory -Force $dir | Out-Null
  $ckpt = Join-Path $dir "checkpoint.pt"
  python "$PSScriptRoot/train_hpatches.py" --data $Data --epochs $Epochs --batch 2 --size 256 --stages 3 --pretrained --out $ckpt --desc-weight $c.desc_weight --geom-weight $c.geom_weight --conf-weight $c.conf_weight
  python "$PSScriptRoot/evaluate_unified.py" --data $Data --ckpt $ckpt --split val --score-mode score --out (Join-Path $dir "unified_score")
  python "$PSScriptRoot/evaluate_unified.py" --data $Data --ckpt $ckpt --split val --score-mode score_x_confidence --out (Join-Path $dir "unified_score_x_confidence")
}
