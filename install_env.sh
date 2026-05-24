#!/usr/bin/env bash
# One-click environment setup for LAMP (PromptLT).
# Usage:
#   bash install_env.sh
#   bash install_env.sh --cpu
#   ENV_NAME=myenv CUDA=12.1 bash install_env.sh
#
# Cluster (prefix env, not ~/.conda):
#   export CONDA_BASE=/mnt/workspace/wxc/miniconda3
#   export CONDA_ENV_PREFIX=/mnt/workspace/wxc/miniconda3/envs/lamp
#   bash install_env.sh
#   conda activate /mnt/workspace/wxc/miniconda3/envs/lamp
#
# Home quota full — alternate layout:
#   export CONDA_STORAGE=/path/B/conda && bash install_env.sh
#
# Use conda -n name instead of -p (e.g. local Mac):
#   USE_CONDA_PREFIX=0 bash install_env.sh
#
# After install:
#   source env.sh
#   export DATA=/path/to/datasets

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-lamp}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
# Workspace miniconda: always create with `conda create -p ...` (not -n lamp in ~/.conda)
CONDA_BASE="${CONDA_BASE:-/mnt/workspace/wxc/miniconda3}"
CONDA_STORAGE="${CONDA_STORAGE:-}"
USE_CONDA_PREFIX="${USE_CONDA_PREFIX:-auto}"   # auto | 0 | 1

_resolve_conda_paths() {
  if [[ -n "${CONDA_STORAGE}" ]]; then
    CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${CONDA_STORAGE}/pkgs}"
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_STORAGE}/envs/${ENV_NAME}}"
    return
  fi
  if [[ "${USE_CONDA_PREFIX}" == "auto" ]]; then
    if [[ -d "${CONDA_BASE}" ]]; then
      USE_CONDA_PREFIX=1
    else
      USE_CONDA_PREFIX=0
    fi
  fi
  if [[ "${USE_CONDA_PREFIX}" == "1" ]]; then
    CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${CONDA_BASE}/pkgs}"
    CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_BASE}/envs/${ENV_NAME}}"
  fi
}
_resolve_conda_paths
DASSL_DIR="${DASSL_DIR:-${REPO_ROOT}/Dassl.pytorch}"
DASSL_REPO="${DASSL_REPO:-https://github.com/KaiyangZhou/Dassl.pytorch.git}"
DASSL_REF="${DASSL_REF:-master}"
DASSL_CLONE_RETRIES="${DASSL_CLONE_RETRIES:-5}"
# Zip fallback when git clone fails (curl 52 / RPC failed on cluster networks)
DASSL_ZIP_URL="${DASSL_ZIP_URL:-https://github.com/KaiyangZhou/Dassl.pytorch/archive/refs/heads/${DASSL_REF}.zip}"
CUDA="${CUDA:-auto}"          # auto | cpu | 11.8 | 12.1 | 12.4
USE_CONDA="${USE_CONDA:-1}"     # 1: conda/mamba; 0: current python + venv

log() { printf '\033[1;32m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

for arg in "$@"; do
  case "$arg" in
    --cpu) CUDA=cpu ;;
    --no-conda) USE_CONDA=0 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) err "Unknown option: $arg (try --help)" ;;
  esac
done

have_cmd() { command -v "$1" >/dev/null 2>&1; }

detect_cuda() {
  if [[ "$CUDA" != "auto" ]]; then
    echo "$CUDA"
    return
  fi
  if have_cmd nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    local ver
    ver="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/p' | head -1)"
    case "$ver" in
      12.4|12.3|12.2|12.1|12.0) echo "12.1" ;;
      11.8|11.7|11.6|11.5|11.4|11.3|11.2|11.1|11.0) echo "11.8" ;;
      *) echo "12.1" ;;
    esac
  else
    echo "cpu"
  fi
}

install_pip_prereqs() {
  # Dassl (and some deps) import numpy inside setup.py. Pip's isolated build env
  # does NOT see packages already in the conda env — install numpy first, then use
  # --no-build-isolation for editable local installs.
  log "Installing pip prerequisites (numpy, wheel, setuptools) ..."
  pip install --upgrade pip setuptools wheel
  pip install "numpy>=1.21.0,<2.0.0"
}

install_pytorch() {
  local mode="$1"
  log "Installing PyTorch (mode=${mode}) ..."
  case "$mode" in
    cpu)
      pip install --upgrade pip
      pip install torch torchvision torchaudio
      ;;
    11.8)
      pip install --upgrade pip
      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
      ;;
    12.1|12.4)
      pip install --upgrade pip
      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
      ;;
    *)
      err "Unsupported CUDA mode: $mode"
      ;;
  esac
}

apply_conda_storage() {
  if [[ -n "${CONDA_PKGS_DIRS}" ]]; then
    mkdir -p "${CONDA_PKGS_DIRS}"
    export CONDA_PKGS_DIRS
    # Prefer large-disk cache over ~/.conda/pkgs
    conda config --prepend pkgs_dirs "${CONDA_PKGS_DIRS}" 2>/dev/null || true
    log "Conda package cache: ${CONDA_PKGS_DIRS}"
  fi
  if [[ -n "${CONDA_ENV_PREFIX}" ]]; then
    mkdir -p "$(dirname "${CONDA_ENV_PREFIX}")"
    log "Conda env prefix: ${CONDA_ENV_PREFIX}"
  fi
}

source_conda_sh() {
  local mgr="$1"
  if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    return
  fi
  # shellcheck disable=SC1091
  source "$("${mgr}" info --base)/etc/profile.d/conda.sh"
}

setup_conda_env() {
  local mgr=""
  if have_cmd mamba; then
    mgr=mamba
  elif have_cmd conda; then
    mgr=conda
  elif [[ -x "${CONDA_BASE}/bin/conda" ]]; then
    mgr="${CONDA_BASE}/bin/conda"
    export PATH="${CONDA_BASE}/bin:${PATH}"
  else
    err "conda not found. Set CONDA_BASE=${CONDA_BASE} or USE_CONDA=0."
  fi

  apply_conda_storage

  if [[ -n "${CONDA_ENV_PREFIX:-}" ]]; then
    log "Using ${mgr} create -p '${CONDA_ENV_PREFIX}' (python=${PYTHON_VERSION}) ..."
    if [[ -d "${CONDA_ENV_PREFIX}/bin" ]]; then
      warn "Env prefix already exists; reusing ${CONDA_ENV_PREFIX}"
    else
      ${mgr} create -y -p "${CONDA_ENV_PREFIX}" "python=${PYTHON_VERSION}"
    fi
  else
    log "Using ${mgr} create -n '${ENV_NAME}' (python=${PYTHON_VERSION}) ..."
    if ${mgr} env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
      warn "Env '${ENV_NAME}' already exists; reusing it."
    else
      ${mgr} create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    fi
  fi

  source_conda_sh "${mgr}"
  if [[ -n "${CONDA_ENV_PREFIX:-}" ]]; then
    conda activate "${CONDA_ENV_PREFIX}"
  else
    conda activate "${ENV_NAME}"
  fi
}

setup_venv() {
  local venv_dir="${REPO_ROOT}/.venv"
  log "Using venv at ${venv_dir} ..."
  if [[ ! -d "$venv_dir" ]]; then
    python3 -m venv "$venv_dir"
  fi
  # shellcheck disable=SC1091
  source "${venv_dir}/bin/activate"
  python -m pip install --upgrade pip wheel setuptools
}

_git_clone_dassl_once() {
  local url="$1"
  log "git clone (depth=1) ${url} -> ${DASSL_DIR}"
  GIT_TERMINAL_PROMPT=0 \
  git -c http.postBuffer=524288000 \
      -c http.lowSpeedLimit=1000 \
      -c http.lowSpeedTime=120 \
      -c http.version=HTTP/1.1 \
      clone --depth 1 --single-branch --branch "${DASSL_REF}" "${url}" "${DASSL_DIR}"
}

_try_git_clone_dassl() {
  local url attempt
  for url in "$@"; do
    [[ -z "${url}" ]] && continue
    for attempt in $(seq 1 "${DASSL_CLONE_RETRIES}"); do
      rm -rf "${DASSL_DIR}"
      log "Dassl git attempt ${attempt}/${DASSL_CLONE_RETRIES}: ${url}"
      if _git_clone_dassl_once "${url}"; then
        return 0
      fi
      warn "git clone failed; retrying in 5s ..."
      sleep 5
    done
  done
  return 1
}

_fetch_dassl_zip() {
  local zip_url="$1"
  local tmp_zip tmp_dir extracted
  tmp_zip="$(mktemp "${TMPDIR:-/tmp}/dassl.XXXXXX.zip")"
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/dassl_extract.XXXXXX")"
  log "Downloading Dassl zip: ${zip_url}"
  if have_cmd curl; then
    curl -fsSL --connect-timeout 30 --max-time 600 -o "${tmp_zip}" "${zip_url}"
  elif have_cmd wget; then
    wget -q -O "${tmp_zip}" "${zip_url}"
  else
    err "Need curl or wget for zip fallback"
  fi
  unzip -q -o "${tmp_zip}" -d "${tmp_dir}"
  rm -f "${tmp_zip}"
  extracted="$(find "${tmp_dir}" -maxdepth 1 -type d -name 'Dassl.pytorch*' | head -1)"
  [[ -n "${extracted}" && -d "${extracted}/dassl" ]] || err "Zip layout unexpected under ${tmp_dir}"
  rm -rf "${DASSL_DIR}"
  mv "${extracted}" "${DASSL_DIR}"
  rm -rf "${tmp_dir}"
  log "Dassl extracted to ${DASSL_DIR}"
}

_try_zip_fetch_dassl() {
  local url attempt
  for url in "$@"; do
    [[ -z "${url}" ]] && continue
    for attempt in $(seq 1 "${DASSL_CLONE_RETRIES}"); do
      log "Dassl zip attempt ${attempt}/${DASSL_CLONE_RETRIES}: ${url}"
      if _fetch_dassl_zip "${url}"; then
        return 0
      fi
      warn "zip download failed; retrying in 5s ..."
      sleep 5
      rm -rf "${DASSL_DIR}"
    done
  done
  return 1
}

_pip_install_dassl_editable() {
  pip install --no-build-isolation -e "${DASSL_DIR}"
}

install_dassl() {
  if [[ -d "${DASSL_DIR}/dassl" ]]; then
    log "Dassl.pytorch already present at ${DASSL_DIR}"
    log "Installing Dassl (editable, --no-build-isolation) ..."
    _pip_install_dassl_editable
    return
  fi

  # Remove broken partial clone from a previous failed run
  if [[ -d "${DASSL_DIR}" ]]; then
    warn "Removing incomplete ${DASSL_DIR}"
    rm -rf "${DASSL_DIR}"
  fi

  # Extra mirrors via space-separated DASSL_REPO_MIRRORS, e.g.:
  #   export DASSL_REPO_MIRRORS="https://ghproxy.net/https://github.com/KaiyangZhou/Dassl.pytorch.git"
  local -a git_urls=("${DASSL_REPO}")
  if [[ -n "${DASSL_REPO_MIRRORS:-}" ]]; then
    read -r -a _mirrors <<< "${DASSL_REPO_MIRRORS}"
    git_urls+=("${_mirrors[@]}")
  fi

  local -a zip_urls=("${DASSL_ZIP_URL}")
  if [[ -n "${DASSL_ZIP_MIRRORS:-}" ]]; then
    read -r -a _zm <<< "${DASSL_ZIP_MIRRORS}"
    zip_urls+=("${_zm[@]}")
  fi

  if _try_git_clone_dassl "${git_urls[@]}"; then
    log "Dassl fetched via git."
  elif _try_zip_fetch_dassl "${zip_urls[@]}"; then
    log "Dassl fetched via zip (git unreachable)."
  else
    err "$(cat <<EOF
Could not download Dassl.pytorch (git RPC/curl 52 is common on cluster networks).

Try one of:
  1) Manual zip on a machine with GitHub access, then rsync to cluster:
       curl -L -o dassl.zip ${DASSL_ZIP_URL}
       unzip dassl.zip && mv Dassl.pytorch-* ${DASSL_DIR}
       bash install_env.sh   # will skip clone if ${DASSL_DIR}/dassl exists

  2) Mirror (set before re-run):
       export DASSL_REPO_MIRRORS="https://ghproxy.net/https://github.com/KaiyangZhou/Dassl.pytorch.git"
       export DASSL_ZIP_MIRRORS="https://ghproxy.net/https://github.com/KaiyangZhou/Dassl.pytorch/archive/refs/heads/${DASSL_REF}.zip"
       bash install_env.sh

  3) Internal git mirror:
       export DASSL_REPO=git@your.gitlab:.../Dassl.pytorch.git
       bash install_env.sh
EOF
)"
  fi

  log "Installing Dassl (editable, --no-build-isolation) ..."
  _pip_install_dassl_editable
}

write_env_snippet() {
  local snippet="${REPO_ROOT}/env.sh"
  cat > "${snippet}" <<EOF
# Generated by install_env.sh — source before training:
#   source ${snippet}
export PROMPTLT_ROOT="${REPO_ROOT}"
export PYTHONPATH="\${PROMPTLT_ROOT}:\${PYTHONPATH:-}"
# Ignore broken packages under ~/.local (e.g. partial torch from home-quota installs)
export PYTHONNOUSERSITE=1
EOF
  if [[ -n "${CONDA_ENV_PREFIX}" ]]; then
    cat >> "${snippet}" <<EOF
# Conda env on large disk (not ~/.conda):
#   conda activate ${CONDA_ENV_PREFIX}
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX}"
EOF
  fi
  if [[ -n "${CONDA_PKGS_DIRS}" ]]; then
    cat >> "${snippet}" <<EOF
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS}"
EOF
  fi
  log "Wrote ${snippet}"
}

verify_install() {
  log "Verifying imports ..."
  export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
  export PYTHONNOUSERSITE=1
  python - <<'PY'
import sys
print("python:", sys.executable)

import torch
print("torch:", torch.__version__, "| path:", torch.__file__)
if "/.local/" in torch.__file__:
    raise SystemExit("ERROR: torch loaded from ~/.local — remove it (see install_env.sh comments)")
print("cuda:", torch.cuda.is_available())

import dassl
print("dassl:", dassl.__version__)

import yacs
from clip import clip
from trainers.lamp import LAMP

print("clip models:", len(clip.available_models()))
print("LAMP trainer: OK")
PY
}

main() {
  log "Repository: ${REPO_ROOT}"
  if [[ -n "${CONDA_ENV_PREFIX:-}" ]]; then
    log "Conda env (prefix): ${CONDA_ENV_PREFIX}"
    log "Conda pkgs cache:   ${CONDA_PKGS_DIRS:-<default>}"
  fi
  local cuda_mode
  cuda_mode="$(detect_cuda)"
  log "PyTorch backend: ${cuda_mode}"
  export TMPDIR="${TMPDIR:-/mnt/workspace/wxc/tmp}"
  mkdir -p "${TMPDIR}" 2>/dev/null || true

  if [[ "$USE_CONDA" == "1" ]]; then
    setup_conda_env
  else
    setup_venv
  fi

  install_pip_prereqs
  if [[ -d "${HOME}/.local/lib/python3.10/site-packages/torch" ]]; then
    warn "Found torch under ~/.local — it can shadow conda and break imports."
    warn "Run: pip uninstall -y torch torchvision torchaudio  (with lamp env active)"
    warn "Or:  rm -rf ~/.local/lib/python3.10/site-packages/torch*"
  fi
  install_pytorch "$cuda_mode"
  pip install -r "${REPO_ROOT}/requirements.txt"
  install_dassl
  write_env_snippet
  verify_install

  log "Done."
  if [[ "$USE_CONDA" == "1" ]]; then
    if [[ -n "${CONDA_ENV_PREFIX}" ]]; then
      log "Activate:  conda activate ${CONDA_ENV_PREFIX}"
    else
      log "Activate:  conda activate ${ENV_NAME}"
    fi
  else
    log "Activate:  source ${REPO_ROOT}/.venv/bin/activate"
  fi
  log "Then:      source ${REPO_ROOT}/env.sh"
  log "Edit DATA paths in scripts/promptlt/*.sh before training."
}

main "$@"
