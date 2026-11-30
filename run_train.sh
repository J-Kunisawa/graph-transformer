#!/usr/bin/env bash

# 円柱周りの流れを学習し、実行ログとチェックポイントを保存する。

# 学習コマンドが失敗したら、ログを tee で保存する場合も停止する。
set -e
set -o pipefail

# プロジェクトの場所、学習設定、保存先。
PROJECT_ROOT="/workspace" 
CONFIG_PATH="${PROJECT_ROOT}/training_config/xdmf_transformer.json"
LOG_DIR="${PROJECT_ROOT}/logs"
CHECKPOINT_DIR="${PROJECT_ROOT}/checkpoints"

mkdir -p "${LOG_DIR}"
mkdir -p "${CHECKPOINT_DIR}"

# 使用する GPU を選び、CPU の並列スレッド数を制限する。
export CUDA_VISIBLE_DEVICES="0"
export OMP_NUM_THREADS=4
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# train.py に渡す学習条件。
PROJECT_NAME="mesh_scaling"
MODEL_SAVE_NAME="mesh_re100/n=40000/re_100_gnn_mp10"  # チェックポイント名
NUM_EPOCHS=300
BATCH_SIZE=4  # 1 バッチあたりのグラフ数
INIT_LR=0.001  # 基準学習率
WARMUP_RATIO=0.02  # 総更新回数に占めるウォームアップの割合
NUM_WORKERS=8  # データローダーのワーカー数
PREFETCH_FACTOR=2  # ワーカーごとに先読みするバッチ数
SEED=42
MODEL_PATH=""  # 重みの読み込み元。空なら新規学習。
RESUME_TRAINING=false  # true ならエポックとオプティマイザの状態も復元する。
USE_PREVIOUS_DATA=false
PREVIOUS_DATA_START=3  # 履歴差分の開始列
PREVIOUS_DATA_END=6  # 履歴差分の終了列。この列自体は含まない。
NO_EDGE_FEATURE=false
USE_PARTITIONING=false
NUM_PARTITIONS=""  # 分割数を指定する場合に設定する。
MAX_NODES_PER_PARTITION=""  # ノード数で分割する場合に設定する。
GRADIENT_BATCH_SIZE=2  # 2 バッチ分の勾配を累積してから重みを更新する。

# 実行ごとにログファイルを分ける。
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
EXEC_LOG="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "========================================================================"
echo "🚀 訓練プロセスを開始します"
echo "   - 開始時刻: $(date)"
echo "   - 使用設定: ${CONFIG_PATH}"
echo "   - 出力ログ: ${EXEC_LOG}"
echo "========================================================================"

# 学習コマンドの引数を組み立てる。実行ログは画面とファイルの両方へ出す。
TRAIN_ARGS=(
    --project_name="${PROJECT_NAME}"
    --training_parameters_path="${CONFIG_PATH}"
    --model_save_name="${MODEL_SAVE_NAME}"
    --resume_training=${RESUME_TRAINING}
    --num_epochs=${NUM_EPOCHS}
    --seed=${SEED}
    --batch_size=${BATCH_SIZE}
    --init_lr=${INIT_LR}
    --warmup_ratio=${WARMUP_RATIO}
    --num_workers=${NUM_WORKERS}
    --prefetch_factor=${PREFETCH_FACTOR}
    --use_previous_data=${USE_PREVIOUS_DATA}
    --previous_data_start=${PREVIOUS_DATA_START}
    --previous_data_end=${PREVIOUS_DATA_END}
    --no_edge_feature=${NO_EDGE_FEATURE}
    --use_partitioning=${USE_PARTITIONING}
    --gradient_batch_size=${GRADIENT_BATCH_SIZE}
)

if [[ -n "${MODEL_PATH}" ]]; then
    TRAIN_ARGS+=(--model_path="${MODEL_PATH}")
fi

if [[ -n "${NUM_PARTITIONS}" ]]; then
    TRAIN_ARGS+=(--num_partitions=${NUM_PARTITIONS})
fi

if [[ -n "${MAX_NODES_PER_PARTITION}" ]]; then
    TRAIN_ARGS+=(--max_nodes_per_partition=${MAX_NODES_PER_PARTITION})
fi

nice -n 10 python3 "${PROJECT_ROOT}/train.py" "${TRAIN_ARGS[@]}" 2>&1 | tee "${EXEC_LOG}"

echo "========================================================================"
echo "🎉 訓練プロセスが正常に終了しました（ログ: ${EXEC_LOG}）"
echo "========================================================================"
