<#
.SYNOPSIS
    Automated baseline & semantic VO benchmark runner (M1 / M2-mask / M2 / M2b / M3) for Windows PowerShell.
    Companion to scripts/run_baselines.sh (IR-6, docs/PROJECT_DEFINITION.md §5.3 & docs/TASK.md §2 Phase 5.7).

.EXAMPLE
    .\scripts\run_baselines.ps1 -Seq 09 -Frames 0:200 -PrecomputeMasks
    .\scripts\run_baselines.ps1 -MaskOnly -Seq 09 -Frames 0:200
    .\scripts\run_baselines.ps1 -Seq 09 -Methods @("m1","m2","m2b","m3") -DryRun
#>

param(
    [string]$Seq = "09",
    [string]$Frames = "",
    [string]$OutRoot = "experiments",
    [string]$OfflineMasks = "",
    [switch]$PrecomputeMasks,
    [switch]$MaskOnly,
    [string[]]$Methods = @("m1", "m2-mask", "m2", "m2b", "m3"),
    [switch]$NoCompensation,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# Detect Python executable (.venv preferred)
if (Test-Path ".\.venv\Scripts\python.exe") {
    $Python = ".\.venv\Scripts\python.exe"
} else {
    $Python = "python"
}

$SeqDir = Join-Path "data\sequences" $Seq
if (-not (Test-Path $SeqDir)) {
    Write-Error "Sequence directory not found: $SeqDir"
    exit 2
}

if ($MaskOnly) {
    $Methods = @("m2-mask")
}

# Optional offline mask precomputation (FR-12)
if ($PrecomputeMasks) {
    $MaskCache = Join-Path "data\masks" $Seq
    Write-Host "=== [PRECOMPUTE] Offline semantic masks -> $MaskCache ===" -ForegroundColor Cyan
    $preArgs = @("-m", "semantic.segmentation", "--config", "configs/hard_temporal.yaml", "--seq", $SeqDir, "--offline")
    if ($Frames -ne "") {
        $preArgs += @("--frames", $Frames)
    }
    if ($DryRun) {
        Write-Host "[DRY-RUN] $Python $($preArgs -join ' ')"
    } else {
        & $Python @preArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $OfflineMasks = $MaskCache
}

# Auto-detect existing offline mask cache
if ($OfflineMasks -eq "") {
    $DefaultCache = Join-Path "data\masks" $Seq
    if ((Test-Path $DefaultCache) -and ((Get-ChildItem -Path $DefaultCache -Filter "*.npz" -ErrorAction SilentlyContinue).Count -gt 0)) {
        $OfflineMasks = $DefaultCache
        Write-Host "[INFO] Auto-detected offline mask cache: $OfflineMasks" -ForegroundColor Yellow
    }
}

$MethodMap = @{
    "m1"            = @{ Config = "configs/baseline.yaml";      Tag = "m1_baseline";      UsesSem = $false }
    "baseline"      = @{ Config = "configs/baseline.yaml";      Tag = "m1_baseline";      UsesSem = $false }
    "m2-mask"       = @{ Config = "configs/mask_only.yaml";     Tag = "m2_mask_only";     UsesSem = $true  }
    "mask_only"     = @{ Config = "configs/mask_only.yaml";     Tag = "m2_mask_only";     UsesSem = $true  }
    "m2"            = @{ Config = "configs/hard_temporal.yaml"; Tag = "m2_hard_temporal"; UsesSem = $true  }
    "hard_temporal" = @{ Config = "configs/hard_temporal.yaml"; Tag = "m2_hard_temporal"; UsesSem = $true  }
    "m2b"           = @{ Config = "configs/soft_weight.yaml";   Tag = "m2b_soft_weight";  UsesSem = $true  }
    "soft_weight"   = @{ Config = "configs/soft_weight.yaml";   Tag = "m2b_soft_weight";  UsesSem = $true  }
    "m3"            = @{ Config = "configs/motion_comp.yaml";   Tag = "m3_motion_comp";   UsesSem = $true  }
    "motion_comp"   = @{ Config = "configs/motion_comp.yaml";   Tag = "m3_motion_comp";   UsesSem = $true  }
}

$RunDirs = @()

foreach ($m in $Methods) {
    $key = $m.ToLower().Trim()
    if (-not $MethodMap.ContainsKey($key)) {
        Write-Error "Unknown method '$m'. Expected: m1, m2-mask, m2, m2b, m3."
        exit 2
    }
    $spec = $MethodMap[$key]
    $OutDir = Join-Path $OutRoot ("seq{0}_{1}" -f $Seq, $spec.Tag)

    $cmdArgs = @("main.py", "--config", $spec.Config, "--seq", $SeqDir, "--out", $OutDir)
    if ($Frames -ne "") {
        $cmdArgs += @("--frames", $Frames)
    }
    if ($spec.UsesSem -and $OfflineMasks -ne "") {
        $cmdArgs += @("--offline-masks", $OfflineMasks)
    }
    if ($NoCompensation -and ($key -eq "m3" -or $key -eq "motion_comp")) {
        $cmdArgs += "--no-compensation"
    }
    if ($DryRun) {
        $cmdArgs += "--dry-run"
    }

    Write-Host ""
    Write-Host "=== [RUN] $($spec.Tag) (seq=$Seq) -> $OutDir ===" -ForegroundColor Green
    & $Python @cmdArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $RunDirs += $OutDir
}

# Print formatted comparison table
if ((-not $DryRun) -and ($RunDirs.Count -gt 0)) {
    Write-Host ""
    Write-Host "=== [SUMMARY] KITTI Sequence $Seq Comparison ===" -ForegroundColor Cyan
    $rows = @()
    foreach ($d in $RunDirs) {
        $mp = Join-Path $d "metrics.json"
        if (Test-Path $mp) {
            $data = Get-Content $mp -Raw | ConvertFrom-Json
            $rows += [PSCustomObject]@{
                Method      = $data.method
                ATE_RMSE_m  = [math]::Round([double]$data.ate.rmse, 4)
                RPE_terr    = [math]::Round([double]$data.rpe.t_err, 3)
                RPE_rerr    = [math]::Round([double]$data.rpe.r_err, 3)
                HessianCond = [math]::Round([double]$data.diagnostics.hessian_cond, 1)
                MeanInliers = [math]::Round([double]$data.diagnostics.mean_inliers, 1)
                MeanFPS     = [math]::Round([double]$data.runtime.mean_fps, 2)
            }
        }
    }
    $rows | Format-Table -AutoSize
}
