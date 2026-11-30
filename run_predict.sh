#!/usr/bin/env bash

# 学習済みモデルで円柱周りの流れを時系列予測し、結果を保存する。

# 推論コマンドが失敗したら、ログを tee で保存する場合も停止する。
set -e
set -o pipefail

# プロジェクトの場所、推論設定、保存先。
PROJECT_ROOT="/workspace"
CONFIG_PATH="${PROJECT_ROOT}/training_config/xdmf_gnn.json"  # モデルと入力列がチェックポイントに合う設定を選ぶ。
LOG_DIR="${PROJECT_ROOT}/logs"
PREDICT_BASE_DIR="${PROJECT_ROOT}/predictions/mesh_re100/n=2000/gt_noaug_mp10"

mkdir -p "${LOG_DIR}"

# 使用する GPU を選び、CPU の並列スレッド数を制限する。
export CUDA_VISIBLE_DEVICES="0"
export OMP_NUM_THREADS=1

# W&B の記録先と、推論に使うチェックポイント。
PROJECT_NAME="mesh_scaling_predict"
MODEL_CHECKPOINT="${PROJECT_ROOT}/checkpoints/mesh_re100/n=2000/re_100_transformer_mp10_noaug_300e_20261110_084136.ckpt"

# チェックポイントが存在することを確認する。
if [ ! -f "${MODEL_CHECKPOINT}" ]; then
    echo "❌ エラー: 指定されたモデルチェックポイントが見つかりません:"
    echo "   ${MODEL_CHECKPOINT}"
    echo "   まずは学習を完了させるか、正しいパスを指定してください。"
    exit 1
fi

# 実行ごとにログファイルと結果の保存先を分ける。
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
EXEC_LOG="${LOG_DIR}/predict_${TIMESTAMP}.log"
PREDICT_OUT_DIR="${PREDICT_BASE_DIR}/${TIMESTAMP}"
mkdir -p "${PREDICT_OUT_DIR}"

echo "========================================================================"
echo "🔮 推論プロセスを開始します"
echo "   - 開始時刻: $(date)"
echo "   - 読込モデル: ${MODEL_CHECKPOINT}"
echo "   - 出力先フォルダ: ${PREDICT_OUT_DIR}"
echo "   - 出力ログ: ${EXEC_LOG}"
echo "========================================================================"

# 時系列予測を実行し、ログを画面とファイルの両方へ出す。
python3 "${PROJECT_ROOT}/predict.py" \
    --project_name="${PROJECT_NAME}" \
    --predict_parameters_path="${CONFIG_PATH}" \
    --model_path="${MODEL_CHECKPOINT}" \
    --prediction_save_path="${PREDICT_OUT_DIR}" \
    --use_previous_data=false \
    --previous_data_start=4 \
    --previous_data_end=7 \
    --no_edge_feature=false \
    2>&1 | tee "${EXEC_LOG}"

echo "========================================================================"
echo "🎉 推論およびシミュレーションファイルのエクスポートが完了しました（ログ: ${EXEC_LOG}）"
echo "========================================================================"
