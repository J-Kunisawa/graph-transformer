import json
import os
import warnings

import torch
from absl import app, flags
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger
from loguru import logger
from torch_geometric.loader import DataLoader

import wandb
from graphphysics.training.lightning_module import LightningModule
from graphphysics.training.parse_parameters import get_dataset, get_history_options, get_preprocessing

# PyG バッチのサイズ推定警告を抑える。
warnings.filterwarnings(
    "ignore", ".*Trying to infer the `batch_size` from an ambiguous collection.*"
)

# float32 の行列積に高速な計算方式を許可する。
torch.set_float32_matmul_precision("high")
# ワーカー間のテンソル共有で、ファイル記述子の消費を抑える。
torch.multiprocessing.set_sharing_strategy("file_system")

FLAGS = flags.FLAGS
flags.DEFINE_string("project_name", "prediction_project", "WandB上に作成する推論プロジェクト名")
flags.DEFINE_string("model_path", None, "読み込む学習済みモデルチェックポイント（.ckpt）のパス（必須）")
flags.DEFINE_bool("no_edge_feature", False, "エッジ特徴量の計算を無効化するかどうか")
flags.DEFINE_string(
    "predict_parameters_path", None, "モデルやインデックス構造が記述された設定JSONファイルのパス（必須）"
)
flags.DEFINE_string(
    "prediction_save_path", "predictions", "生成されたXDMFシミュレーション結果ファイルをエクスポートする保存先フォルダ"
)

# 履歴を使う場合の入力列。
flags.DEFINE_bool("use_previous_data", None, "1ステップ前の履歴を使用するか。省略時は設定ファイルに従う")
flags.DEFINE_integer("previous_data_start", None, "特徴量内の履歴開始列。省略時は設定ファイルに従う")
flags.DEFINE_integer("previous_data_end", None, "特徴量内の履歴終了列。省略時は設定ファイルに従う")
flags.DEFINE_bool("use_test", True, "推論時に test_path を使用するか（True の場合 test_path を強制使用）")


def main(argv):
    del argv

    if not FLAGS.predict_parameters_path:
        raise ValueError("--predict_parameters_path で設定JSONファイルのパスを指定する必要があります。")
    if not FLAGS.model_path:
        raise ValueError("--model_path で学習済みチェックポイント（.ckpt）のパスを指定する必要があります。")

    parameters_path = FLAGS.predict_parameters_path
    logger.info(f"Opening prediction parameters from {parameters_path}")
    try:
        with open(parameters_path, "r") as fp:
            parameters = json.load(fp)
    except Exception as e:
        logger.error(f"設定JSONファイルの読み込みに失敗しました: {e}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb_project_name = FLAGS.project_name
    model_path = FLAGS.model_path
    use_edge_feature = not FLAGS.no_edge_feature
    use_previous_data, previous_data_start, previous_data_end = get_history_options(
        parameters, FLAGS.use_previous_data, FLAGS.previous_data_start, FLAGS.previous_data_end,
    )
    prediction_save_path = FLAGS.prediction_save_path

    # 学習時と同じデータセット固有の前処理を選ぶ。
    extra_node_features = None
    extra_features_type = parameters.get("transformations", {}).get("preprocessing", {}).get("extra_features")
    if extra_features_type == "aneurysm":
        from graphphysics.external.aneurysm import build_features as extra_node_features
    elif extra_features_type == "panels":
        from graphphysics.external.panels import build_features as extra_node_features
    elif extra_features_type == "bezier":
        from graphphysics.external.bezier import add_bezier_node_type as extra_node_features
    elif extra_features_type == "append_previous":
        from graphphysics.external.append_previous import build_features as extra_node_features

    # 推論ではノイズを加えず、学習時と同じ特徴量の並びを使う。
    preprocessing = get_preprocessing(
        param=parameters,
        device=device,
        use_edge_feature=use_edge_feature,
        remove_noise=True,
        extra_node_features=extra_node_features,
    )

    # 既定ではテスト分割を使う。use_test を無効にすると学習分割を使う。
    use_test = FLAGS.use_test
    predict_dataset = get_dataset(
        param=parameters,
        preprocessing=preprocessing,
        use_edge_feature=use_edge_feature,
        use_previous_data=use_previous_data,
        switch_to_val=False,
        use_test=use_test,
    )

    dataset_cfg = parameters.get("dataset", {})
    logger.info(f"Configured train_path: {dataset_cfg.get('train_path')}")
    logger.info(f"Configured val_path: {dataset_cfg.get('val_path')}")
    logger.info(f"Configured test_path: {dataset_cfg.get('test_path')}")

    dataset_path_log = getattr(predict_dataset, "h5_path", None) or getattr(predict_dataset, "xdmf_folder", None)
    logger.info(f"Using dataset path: {dataset_path_log}")

    # 前回の予測を次の入力に使うため、フレームを順番に 1 件ずつ渡す。
    predict_dataloader_kwargs = {
        "dataset": predict_dataset,
        "shuffle": False, 
        "batch_size": 1,   
        "num_workers": 10,  # ワーカーは入力を先読みし、予測保存はメインプロセスで行う。
    }
    predict_dataloader = DataLoader(**predict_dataloader_kwargs)

    prev_data_kwargs = dict(
        use_previous_data=use_previous_data,
        previous_data_start=previous_data_start,
        previous_data_end=previous_data_end,
    )
        
    # チェックポイントから重みと出力列の予測方式を復元する。
    logger.info(f"Loading model from checkpoint: {model_path}")
    lightning_module = LightningModule.load_from_checkpoint(
        checkpoint_path=model_path,
        parameters=parameters,
        restore_checkpoint_output_mode=True,
        trajectory_length=predict_dataset.trajectory_length,
        timestep=predict_dataset.dt,
        prediction_save_path=prediction_save_path,
        **prev_data_kwargs,
    )

    wandb_init_timeout = float(os.getenv("WANDB_INIT_TIMEOUT", "90"))
    if wandb_init_timeout <= 0:
        raise ValueError("WANDB_INIT_TIMEOUT は正の値である必要があります。")
    wandb_run = wandb.init(
        project=wandb_project_name,
        settings=wandb.Settings(init_timeout=wandb_init_timeout),
    )
    wandb_logger = WandbLogger(experiment=wandb_run)

    wandb_logger.experiment.config.update(
        {
            "architecture": parameters["model"]["type"],
            "#_layers": parameters["model"]["message_passing_num"],
            "#_neurons": parameters["model"]["hidden_size"],
            "#_hops": parameters["dataset"]["khop"],
        }
    )

    # 勾配を記録せず、1 デバイスで推論する。
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        logger=wandb_logger,
        devices=1,
        inference_mode=True, 
    )

    # 時系列をロールアウトし、各フレームを XDMF/HDF5 に保存する。
    logger.success("Starting prediction")
    trainer.predict(model=lightning_module, dataloaders=predict_dataloader)


if __name__ == "__main__":
    # データローダーのワーカーは独立したプロセスとして起動する。
    torch.multiprocessing.set_start_method("spawn")
    app.run(main)
