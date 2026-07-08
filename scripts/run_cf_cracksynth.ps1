param(
  [ValidateSet("dry", "paper")]
  [string]$Preset = "dry",
  [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

if ($Preset -eq "dry") {
  python tools/make_demo_dataset.py --out demo_data --image-size 96 --overwrite
  python tools/run_full_pipeline.py --config configs/demo_cpu.yaml --device $Device --dry-run
} else {
  python tools/run_full_pipeline.py --config configs/paper_cf_cracksynth.yaml --device $Device
}
