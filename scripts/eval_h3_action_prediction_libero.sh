#!/usr/bin/env bash
set -euo pipefail

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "缺少必需环境变量：$name" >&2
    exit 2
  fi
}

require_file() {
  local label="$1"
  local path="$2"
  if [[ ! -f "$path" ]]; then
    echo "$label 文件不存在：$path" >&2
    exit 2
  fi
}

require_dir() {
  local label="$1"
  local path="$2"
  if [[ ! -d "$path" ]]; then
    echo "$label 目录不存在：$path" >&2
    exit 2
  fi
}

require_env H3_ROOT

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODE="${MODE:-initialization-smoke}"
GPU_IDS="${GPU_IDS:-0}"
PYTHON_BIN="${PYTHON_BIN:-$H3_ROOT/.venv-fastwam/bin/python}"
MINIMAX_H3="${MINIMAX_H3:-$H3_ROOT/models/MiniMax-H3/FL2VA}"
ACTION_INIT="${ACTION_INIT:-$H3_ROOT/FastWAM-H3-scheme-a-verify/checkpoints/H3ActionDiT_video_interp_1024hdim.pt}"
LIBERO_ROOT="${LIBERO_ROOT:-$H3_ROOT/FastWAM/data/libero_mujoco3.3.2}"
CHECKPOINT="${CHECKPOINT:-}"
CONDITION_AUDIT="${CONDITION_AUDIT:-}"
TRAINING_DATASET_STATS_SHA256="${TRAINING_DATASET_STATS_SHA256:-}"

require_env SAMPLE_MANIFEST
require_env CONDITION_CACHE
require_env DATASET_STATS
require_dir "评测代码仓" "$REPO_DIR"
require_dir "MiniMax-H3 FL2VA" "$MINIMAX_H3"
require_file "Action 初始化权重" "$ACTION_INIT"
require_file "dataset stats" "$DATASET_STATS"
require_file "sample manifest" "$SAMPLE_MANIFEST"
require_dir "schema-5 condition cache" "$CONDITION_CACHE"
require_file "Python" "$PYTHON_BIN"

python_realpath="$(readlink -f "$PYTHON_BIN")"
default_python_home="$(dirname "$(dirname "$python_realpath")")"
PYTHON_HOME_PREFIX="${PYTHON_HOME_PREFIX:-$default_python_home}"
require_dir "Python stdlib" "$PYTHON_HOME_PREFIX/lib/python3.11/encodings"

case "$MODE" in
  initialization-smoke)
    if [[ -n "$CHECKPOINT" ]]; then
      echo "initialization-smoke 不允许设置 CHECKPOINT" >&2
      exit 2
    fi
    ;;
  checkpoint-smoke)
    require_file "Scheme-A checkpoint" "$CHECKPOINT"
    ;;
  formal)
    require_file "Scheme-A checkpoint" "$CHECKPOINT"
    require_file "完整 condition cache audit" "$CONDITION_AUDIT"
    if [[ ! "$TRAINING_DATASET_STATS_SHA256" =~ ^sha256:[0-9a-f]{64}$ ]]; then
      echo "formal 必须设置 TRAINING_DATASET_STATS_SHA256=sha256:<64位小写hex>" >&2
      exit 2
    fi
    ;;
  *)
    echo "MODE 只能是 initialization-smoke、checkpoint-smoke 或 formal" >&2
    exit 2
    ;;
esac

IFS=',' read -r -a gpu_array <<< "$GPU_IDS"
if [[ "${#gpu_array[@]}" -lt 1 ]]; then
  echo "GPU_IDS 至少需要一张 GPU" >&2
  exit 2
fi
for gpu_id in "${gpu_array[@]}"; do
  if [[ ! "$gpu_id" =~ ^[0-9]+$ ]]; then
    echo "GPU_IDS 必须是逗号分隔的非负整数：$GPU_IDS" >&2
    exit 2
  fi
done
NPROC_PER_NODE="${#gpu_array[@]}"

for suite in spatial object goal 10; do
  require_dir \
    "LIBERO ${suite}" \
    "$LIBERO_ROOT/libero_${suite}_no_noops_lerobot"
done

if [[ -z "${OUTPUT_DIR:-}" ]]; then
  if [[ -n "$CHECKPOINT" ]]; then
    checkpoint_label="$(basename "$CHECKPOINT")"
    checkpoint_label="${checkpoint_label%.pt}"
  else
    checkpoint_label="initialization"
  fi
  run_id="$(date +%Y%m%d-%H%M%S)-$$"
  OUTPUT_DIR="$H3_ROOT/h3_action_eval_artifacts/action_prediction/$checkpoint_label/$run_id"
fi

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$H3_ROOT/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTHONHOME="$PYTHON_HOME_PREFIX"

python_paths=(
  "$REPO_DIR/src"
  "$REPO_DIR"
  "$H3_ROOT/.deps-h3-test"
  "$H3_ROOT/.deps-transformers-4.57.6"
  "$H3_ROOT/.venv-fastwam/lib/python3.11/site-packages"
)
joined_pythonpath=""
for path in "${python_paths[@]}"; do
  if [[ -d "$path" ]]; then
    joined_pythonpath="${joined_pythonpath:+$joined_pythonpath:}$path"
  fi
done
export PYTHONPATH="${joined_pythonpath}${PYTHONPATH:+:$PYTHONPATH}"

checkpoint_override="null"
audit_override="null"
training_stats_override="null"
if [[ -n "$CHECKPOINT" ]]; then
  checkpoint_override="$CHECKPOINT"
fi
if [[ -n "$CONDITION_AUDIT" ]]; then
  audit_override="$CONDITION_AUDIT"
fi
if [[ -n "$TRAINING_DATASET_STATS_SHA256" ]]; then
  training_stats_override="$TRAINING_DATASET_STATS_SHA256"
fi

dataset_dirs="[$LIBERO_ROOT/libero_spatial_no_noops_lerobot,$LIBERO_ROOT/libero_object_no_noops_lerobot,$LIBERO_ROOT/libero_goal_no_noops_lerobot,$LIBERO_ROOT/libero_10_no_noops_lerobot]"

mkdir -p "$OUTPUT_DIR"
cd "$REPO_DIR"

echo "开始 H3 offline action-chunk 评测"
echo "  mode=$MODE"
echo "  GPUs=$GPU_IDS ($NPROC_PER_NODE processes)"
echo "  output=$OUTPUT_DIR"

"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="$NPROC_PER_NODE" \
  scripts/eval_h3_action_prediction.py \
  task=libero_h3_uncond_2cam224_1e-4 \
  mixed_precision=bf16 \
  "model.model_path=$MINIMAX_H3" \
  "model.action_dit_pretrained_path=$ACTION_INIT" \
  model.load_text_encoder=false \
  +model.load_vae=true \
  model.action_fps=192.0 \
  "data.train.dataset_dirs=$dataset_dirs" \
  "+data.train.pretrained_norm_stats=$DATASET_STATS" \
  "data.train.h3_condition_cache_dir=$CONDITION_CACHE" \
  +data.train.h3_vae_cache_dir=null \
  data.train.skip_padding_as_possible=false \
  "+action_prediction_eval.mode=$MODE" \
  "+action_prediction_eval.sample_manifest=$SAMPLE_MANIFEST" \
  "+action_prediction_eval.checkpoint_path=$checkpoint_override" \
  "+action_prediction_eval.condition_audit=$audit_override" \
  "+action_prediction_eval.training_dataset_stats_sha256=$training_stats_override" \
  "+action_prediction_eval.output_dir=$OUTPUT_DIR"
