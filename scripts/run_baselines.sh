#!/usr/bin/env bash
# Automated baseline & semantic VO benchmark runner (M1 / M2-mask / M2 / M2b / M3).
# Implements IR-6 (docs/PROJECT_DEFINITION.md §5.3 & docs/TASK.md §2 Phase 5.7).
#
# Usage:
#   bash scripts/run_baselines.sh --seq 09
#   bash scripts/run_baselines.sh --seq 09 --frames 0:200 --precompute-masks
#   bash scripts/run_baselines.sh --mask-only --seq 09 --frames 0:200
#   bash scripts/run_baselines.sh --seq 09 --methods m1,m2,m2b,m3 --dry-run

set -euo pipefail

SEQ="09"
FRAMES=""
OUT_ROOT="experiments"
OFFLINE_MASKS=""
PRECOMPUTE_MASKS=0
MASK_ONLY=0
NO_COMP=0
DRY_RUN=0
METHODS="m1,m2-mask,m2,m2b,m3"

# Detect Python interpreter (.venv first, then system python)
if [[ -x ".venv/Scripts/python.exe" ]]; then
    PYTHON=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="python3"
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seq)
            SEQ="$2"; shift 2 ;;
        --frames)
            FRAMES="$2"; shift 2 ;;
        --out-root)
            OUT_ROOT="$2"; shift 2 ;;
        --offline-masks)
            OFFLINE_MASKS="$2"; shift 2 ;;
        --precompute-masks)
            PRECOMPUTE_MASKS=1; shift ;;
        --mask-only)
            MASK_ONLY=1; shift ;;
        --methods)
            METHODS="$2"; shift 2 ;;
        --no-compensation)
            NO_COMP=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,11p' "$0"; exit 0 ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2; exit 2 ;;
    esac
done

SEQ_DIR="data/sequences/${SEQ}"
if [[ ! -d "${SEQ_DIR}" ]]; then
    echo "[ERROR] Sequence directory not found: ${SEQ_DIR}" >&2
    exit 2
fi

if [[ "${MASK_ONLY}" -eq 1 ]]; then
    METHODS="m2-mask"
fi

# Optional offline mask precomputation (FR-12)
if [[ "${PRECOMPUTE_MASKS}" -eq 1 ]]; then
    MASK_CACHE="data/masks/${SEQ}"
    echo "=== [PRECOMPUTE] Offline semantic masks -> ${MASK_CACHE} ==="
    PRE_CMD=("${PYTHON}" -m semantic.segmentation --config configs/hard_temporal.yaml --seq "${SEQ_DIR}" --offline)
    if [[ -n "${FRAMES}" ]]; then
        PRE_CMD+=(--frames "${FRAMES}")
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] ${PRE_CMD[*]}"
    else
        "${PRE_CMD[@]}"
    fi
    OFFLINE_MASKS="${MASK_CACHE}"
fi

# Auto-detect existing offline mask cache if user did not specify one
if [[ -z "${OFFLINE_MASKS}" && -d "data/masks/${SEQ}" ]]; then
    if compgen -G "data/masks/${SEQ}/*.npz" > /dev/null; then
        OFFLINE_MASKS="data/masks/${SEQ}"
        echo "[INFO] Auto-detected offline mask cache: ${OFFLINE_MASKS}"
    fi
fi

IFS=',' read -r -a METHOD_LIST <<< "${METHODS}"
RUN_DIRS=()

for m in "${METHOD_LIST[@]}"; do
    m_lower="$(echo "${m}" | tr '[:upper:]' '[:lower:]' | xargs)"
    case "${m_lower}" in
        m1|baseline)
            CFG="configs/baseline.yaml"
            TAG="m1_baseline"
            USES_SEM=0
            ;;
        m2-mask|mask_only)
            CFG="configs/mask_only.yaml"
            TAG="m2_mask_only"
            USES_SEM=1
            ;;
        m2|hard_temporal)
            CFG="configs/hard_temporal.yaml"
            TAG="m2_hard_temporal"
            USES_SEM=1
            ;;
        m2b|soft_weight)
            CFG="configs/soft_weight.yaml"
            TAG="m2b_soft_weight"
            USES_SEM=1
            ;;
        m3|motion_comp)
            CFG="configs/motion_comp.yaml"
            TAG="m3_motion_comp"
            USES_SEM=1
            ;;
        *)
            echo "[ERROR] Unknown method '${m}'. Expected: m1, m2-mask, m2, m2b, m3." >&2
            exit 2
            ;;
    esac

    OUT_DIR="${OUT_ROOT}/seq${SEQ}_${TAG}"
    CMD=("${PYTHON}" main.py --config "${CFG}" --seq "${SEQ_DIR}" --out "${OUT_DIR}")
    if [[ -n "${FRAMES}" ]]; then
        CMD+=(--frames "${FRAMES}")
    fi
    if [[ "${USES_SEM}" -eq 1 && -n "${OFFLINE_MASKS}" ]]; then
        CMD+=(--offline-masks "${OFFLINE_MASKS}")
    fi
    if [[ "${NO_COMP}" -eq 1 && "${m_lower}" == "m3" ]]; then
        CMD+=(--no-compensation)
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        CMD+=(--dry-run)
    fi

    echo ""
    echo "=== [RUN] ${TAG} (seq=${SEQ}) -> ${OUT_DIR} ==="
    "${CMD[@]}"
    RUN_DIRS+=("${OUT_DIR}")
done

# Print aggregate comparison table when not in dry-run mode
if [[ "${DRY_RUN}" -eq 0 && "${#RUN_DIRS[@]}" -gt 0 ]]; then
    echo ""
    echo "=== [SUMMARY] KITTI Sequence ${SEQ} Comparison ==="
    "${PYTHON}" - "${RUN_DIRS[@]}" <<'PY'
import json
import sys
from pathlib import Path

header = f"{'Method':<20} {'ATE RMSE [m]':>12} {'RPE t_err [%]':>14} {'RPE r_err':>11} {'Hessian':>10} {'Inliers':>9} {'FPS':>7}"
print(header)
print("-" * len(header))
for d in sys.argv[1:]:
    mp = Path(d) / "metrics.json"
    if not mp.is_file():
        continue
    data = json.loads(mp.read_text(encoding="utf-8"))
    method = str(data.get("method", Path(d).name))
    ate = data.get("ate", {}).get("rmse", float("nan"))
    terr = data.get("rpe", {}).get("t_err", float("nan"))
    rerr = data.get("rpe", {}).get("r_err", float("nan"))
    hess = data.get("diagnostics", {}).get("hessian_cond", float("nan"))
    inl = data.get("diagnostics", {}).get("mean_inliers", float("nan"))
    fps = data.get("runtime", {}).get("mean_fps", float("nan"))
    print(f"{method:<20} {ate:12.4f} {terr:14.3f} {rerr:11.3f} {hess:10.1f} {inl:9.1f} {fps:7.2f}")
PY
fi
