#!/usr/bin/env bash
# setup_runpod.sh — Bootstrap a RunPod pod for HLoMoE training
#
# Usage:
#   # Fresh pod, download everything
#   bash setup_runpod.sh --git-url https://github.com/user/hlomoe --download-models --download-datasets
#
#   # Resume pod with code already on volume
#   bash setup_runpod.sh --local-src /runpod-volume/hlomoe
#
#   # Just install deps and create dirs (code already present)
#   bash setup_runpod.sh

set -euo pipefail

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'  # no color

info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
section() { echo -e "\n${BOLD}${CYAN}=== $* ===${NC}"; }

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
GIT_URL=""
LOCAL_SRC=""
DOWNLOAD_MODELS=false
DOWNLOAD_DATASETS=false

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --git-url)
            GIT_URL="$2"
            shift 2
            ;;
        --local-src)
            LOCAL_SRC="$2"
            shift 2
            ;;
        --download-models)
            DOWNLOAD_MODELS=true
            shift
            ;;
        --download-datasets)
            DOWNLOAD_DATASETS=true
            shift
            ;;
        -h|--help)
            grep '^#' "$0" | grep -v '#!/' | sed 's/^# *//'
            exit 0
            ;;
        *)
            error "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Detect pod storage
# ---------------------------------------------------------------------------
section "Detecting Storage"

if [[ -d /runpod-volume ]]; then
    VOLUME=/runpod-volume
    info "RunPod network volume found at /runpod-volume"
else
    VOLUME="$HOME"
    warn "No /runpod-volume found — using $HOME (ephemeral storage)"
fi

WORK_DIR="${VOLUME}/hlomoe"
HF_HOME_DIR="${VOLUME}/hf_cache"

export HF_HOME="${HF_HOME_DIR}"
info "HF_HOME set to ${HF_HOME}"

# Pass through HF token if provided via pod env var
if [[ -n "${POD_HF_TOKEN:-}" ]]; then
    export HF_TOKEN="${POD_HF_TOKEN}"
    info "HF_TOKEN set from POD_HF_TOKEN"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    info "HF_TOKEN already set in environment"
else
    warn "No HF_TOKEN set — private datasets will not be accessible"
fi

# ---------------------------------------------------------------------------
# Code acquisition
# ---------------------------------------------------------------------------
section "Acquiring Code"

if [[ -n "$LOCAL_SRC" ]]; then
    if [[ ! -d "$LOCAL_SRC" ]]; then
        error "Local source path does not exist: $LOCAL_SRC"
        exit 1
    fi
    if [[ "$LOCAL_SRC" != "$WORK_DIR" ]]; then
        info "Syncing from $LOCAL_SRC → $WORK_DIR"
        mkdir -p "$WORK_DIR"
        rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '*.pyc' \
              --exclude 'checkpoints/*.pt' \
              "${LOCAL_SRC}/" "${WORK_DIR}/"
    else
        info "Source is already at $WORK_DIR — skipping sync"
    fi
elif [[ -n "$GIT_URL" ]]; then
    if [[ -d "${WORK_DIR}/.git" ]]; then
        info "Repo exists at $WORK_DIR — pulling latest"
        git -C "$WORK_DIR" pull --ff-only
    else
        info "Cloning $GIT_URL → $WORK_DIR"
        git clone "$GIT_URL" "$WORK_DIR"
    fi
else
    # No source specified — assume we're running from within the repo
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [[ -f "${SCRIPT_DIR}/requirements.txt" ]]; then
        WORK_DIR="$SCRIPT_DIR"
        info "Running in-place from $WORK_DIR"
    else
        error "No --git-url or --local-src provided and no requirements.txt found in script dir"
        error "Either pass --git-url <url> or --local-src <path>"
        exit 1
    fi
fi

cd "$WORK_DIR"
info "Working directory: $WORK_DIR"

# ---------------------------------------------------------------------------
# Python environment
# ---------------------------------------------------------------------------
section "Python Environment"

PYTHON=$(command -v python3 || command -v python)
PIP=$(command -v pip3 || command -v pip)

info "Python: $($PYTHON --version)"
info "Pip:    $($PIP --version)"

if [[ ! -f "${WORK_DIR}/requirements.txt" ]]; then
    error "requirements.txt not found in $WORK_DIR"
    exit 1
fi

info "Installing requirements..."
$PIP install --upgrade pip --quiet
$PIP install -r "${WORK_DIR}/requirements.txt" --quiet
info "Requirements installed"

# ---------------------------------------------------------------------------
# Required directories
# ---------------------------------------------------------------------------
section "Creating Directories"

CHECKPOINT_DIR="${WORK_DIR}/checkpoints"
LOG_DIR="${WORK_DIR}/logs"
DATA_DIR="${WORK_DIR}/data"

mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR" "$DATA_DIR" "$HF_HOME_DIR"
info "checkpoints/ : $CHECKPOINT_DIR"
info "logs/        : $LOG_DIR"
info "data/        : $DATA_DIR"
info "hf_cache/    : $HF_HOME_DIR"

# ---------------------------------------------------------------------------
# Optional: pre-download models
# ---------------------------------------------------------------------------
if $DOWNLOAD_MODELS; then
    section "Pre-downloading Models"

    info "Downloading ByteDance/Ouro-2.6B..."
    $PYTHON -c "
from huggingface_hub import snapshot_download
import os
snapshot_download('ByteDance/Ouro-2.6B', cache_dir=os.environ['HF_HOME'])
print('  Ouro-2.6B: done')
"

    info "Downloading allenai/OLMoE-1B-7B-0924..."
    $PYTHON -c "
from huggingface_hub import snapshot_download
import os
snapshot_download('allenai/OLMoE-1B-7B-0924', cache_dir=os.environ['HF_HOME'])
print('  OLMoE-1B-7B-0924: done')
"
fi

# ---------------------------------------------------------------------------
# Optional: pre-download + tokenize datasets
# ---------------------------------------------------------------------------
if $DOWNLOAD_DATASETS; then
    section "Pre-downloading and Tokenizing Datasets"

    PREPARE_SCRIPT="${WORK_DIR}/scripts/prepare_corpus.py"
    if [[ ! -f "$PREPARE_SCRIPT" ]]; then
        error "prepare_corpus.py not found at $PREPARE_SCRIPT"
        exit 1
    fi

    info "Running prepare_corpus.py --phase all ..."
    $PYTHON "$PREPARE_SCRIPT" \
        --phase all \
        --output-dir "$DATA_DIR" \
        ${HF_TOKEN:+--hf-token "$HF_TOKEN"}
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section "Summary"

echo ""
echo -e "${BOLD}GPU Info:${NC}"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader \
        | awk -F', ' '{printf "  %-30s total=%-8s free=%s\n", $1, $2, $3}'
else
    warn "nvidia-smi not found — no GPU info available"
fi

echo ""
echo -e "${BOLD}Disk Space:${NC}"
df -h "$VOLUME" | awk 'NR==2 {printf "  Volume (%s): %s used of %s (%s full)\n", $6, $3, $2, $5}'
df -h /tmp      | awk 'NR==2 {printf "  /tmp:         %s used of %s (%s full)\n", $3, $2, $5}'

echo ""
echo -e "${BOLD}Checkpoints:${NC}"
if compgen -G "${CHECKPOINT_DIR}/*.pt" > /dev/null 2>&1; then
    ls -lh "${CHECKPOINT_DIR}"/*.pt | awk '{printf "  %s  %s\n", $5, $9}'
else
    echo "  (none found)"
fi

echo ""
echo -e "${BOLD}Tokenized Datasets:${NC}"
for phase_dir in "${DATA_DIR}"/phase*_packed; do
    if [[ -d "$phase_dir" ]]; then
        size=$(du -sh "$phase_dir" 2>/dev/null | cut -f1)
        echo "  ${phase_dir##*/}: $size"
    fi
done
if ! compgen -G "${DATA_DIR}/phase*_packed" > /dev/null 2>&1; then
    echo "  (none — run with --download-datasets or: python scripts/prepare_corpus.py --phase all)"
fi

echo ""
echo -e "${BOLD}What to run next:${NC}"

# Determine next logical step
if [[ ! -f "${CHECKPOINT_DIR}/olmoe_experts.pt" ]]; then
    echo -e "  ${YELLOW}1.${NC} Extract OLMoE weights first:"
    echo "     python scripts/extract_weights.py"
    echo ""
fi

LATEST_PHASE1=$(ls -t "${CHECKPOINT_DIR}"/phase1_step*.pt 2>/dev/null | head -1 || true)
LATEST_PHASE2=$(ls -t "${CHECKPOINT_DIR}"/phase2_step*.pt 2>/dev/null | head -1 || true)
LATEST_PHASE3=$(ls -t "${CHECKPOINT_DIR}"/phase3_step*.pt 2>/dev/null | head -1 || true)

if [[ -n "$LATEST_PHASE3" ]]; then
    echo -e "  ${GREEN}Phase 3 in progress.${NC} Resume:"
    echo "     python scripts/train_phase3.py --resume ${LATEST_PHASE3}"
elif [[ -n "$LATEST_PHASE2" ]]; then
    echo -e "  ${GREEN}Phase 2 in progress.${NC} Resume:"
    echo "     python scripts/train_phase2.py --resume ${LATEST_PHASE2}"
    echo "  Or start Phase 3:"
    echo "     python scripts/train_phase3.py"
elif [[ -n "$LATEST_PHASE1" ]]; then
    echo -e "  ${GREEN}Phase 1 in progress.${NC} Resume:"
    echo "     python scripts/train_phase1.py --resume ${LATEST_PHASE1}"
    echo "  Or start Phase 2 (if Phase 1 complete):"
    echo "     python scripts/train_phase2.py"
else
    echo -e "  ${CYAN}Start Phase 1 training:${NC}"
    echo "     python scripts/train_phase1.py --steps 610000 --batch-size 4 --seq-len 2048"
fi

echo ""
echo -e "  Full docs: ${WORK_DIR}/README.md"
echo ""
echo -e "${GREEN}Setup complete.${NC}"
