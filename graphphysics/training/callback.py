import os
from typing import List

import lightning.pytorch as pl
import numpy as np
import pyvista as pv
import torch
from lightning.pytorch.callbacks import Callback
from torch_geometric.data import Data, Dataset

import wandb
from graphphysics.training.lightning_module import build_mask
from graphphysics.utils.pyvista_mesh import convert_to_pyvista_mesh


class LogPyVistaPredictionsCallback(Callback):
    """検証エポックの終わりに、予測と教師値を PyVista で描画して W&B に記録する。"""

    def __init__(
        self, dataset: Dataset, indices: List[int], output_dir: str = "predictions"
    ):
        """indices は静止画に使うサンプル番号。2 件以上なら先頭から末尾の直前までを動画にする。"""
        super().__init__()
        self.dataset = dataset
        self.indices = indices
        self.output_dir = output_dir

    def _forward_with_autocast_if_needed(
        self, model: pl.LightningModule, graph: Data
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CUDA 上でモデルの重みが半精度なら、同じ精度で自動混合精度を有効にして推論する。"""
        first_param = next(model.parameters(), None)
        use_cuda_autocast = (
            graph.x.is_cuda
            and first_param is not None
            and first_param.dtype in (torch.float16, torch.bfloat16)
        )
        if use_cuda_autocast:
            with torch.autocast(device_type="cuda", dtype=first_param.dtype):
                return model(graph)
        return model(graph)

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ):
        """選択したサンプルの静止画と、連続するフレームのロールアウト動画を記録する。"""
        os.makedirs(self.output_dir, exist_ok=True)
        model = pl_module
        device = model.device

        images = []
        ground_truth = []

        # 選んだサンプルごとに、1 ステップ先の予測と教師値を描画する。
        with torch.no_grad():
            for idx in self.indices:
                graph = self.dataset[idx].to(device)
                
                _, _, predicted_outputs = self._forward_with_autocast_if_needed(
                    model, graph
                )

                graph.x = predicted_outputs
                
                feature_names = model.param.get("dataset", {}).get("feature_names", None)

                predicted_mesh = self._convert_to_pyvista_mesh(graph, feature_names)

                img = self._generate_pyvista_image(predicted_mesh, feature_names)
                images.append(
                    wandb.Image(img, caption=f"Prediction: Sample Index: {idx}")
                )

                graph.x = graph.y
                ground_truth_mesh = self._convert_to_pyvista_mesh(graph, feature_names)

                img = self._generate_pyvista_image(ground_truth_mesh, feature_names)
                ground_truth.append(
                    wandb.Image(img, caption=f"Ground Truth: Sample Index: {idx}"),
                )

        wandb_logger = trainer.logger
        wandb_logger.experiment.log({"pyvista_predictions": images})
        wandb_logger.experiment.log({"pyvista_ground_truth": ground_truth})

        frames_predictions = []
        frames_ground_truth = []
        predicted_outputs = None

        # 連続した区間をロールアウトし、予測と教師値の動画を作る。
        if len(self.indices) > 1:
            with torch.no_grad():
                for idx in range(self.indices[0], self.indices[-1]):
                    graph = self.dataset[idx].to(device)

                    # 2 ステップ目からは、前回の予測を次の入力に使う。
                    if predicted_outputs is not None:
                        graph.x[
                            :,
                            model.model.output_index_start : model.model.output_index_end,
                        ] = predicted_outputs.detach()

                    mask = build_mask(model.param, graph)
                    target = graph.y

                    _, _, predicted_outputs = self._forward_with_autocast_if_needed(
                        model, graph
                    )
                    
                    # 境界条件に該当するノードは教師値で上書きする。
                    predicted_outputs[mask] = target[mask]

                    graph.x = predicted_outputs
                    
                    feature_names = model.param.get("dataset", {}).get("feature_names", None)

                    predicted_mesh = self._convert_to_pyvista_mesh(graph, feature_names)
                    img = self._generate_pyvista_image(predicted_mesh, feature_names)
                    
                    img_array = np.array(img).astype(np.uint8)
                    frames_predictions.append(img_array)

                    graph.x = graph.y
                    ground_truth_mesh = self._convert_to_pyvista_mesh(graph, feature_names)

                    img = self._generate_pyvista_image(ground_truth_mesh, feature_names)
                    img_array = np.array(img).astype(np.uint8)
                    frames_ground_truth.append(img_array)

            frames_predictions = np.stack(frames_predictions, axis=0)  
            frames_ground_truth = np.stack(frames_ground_truth, axis=0)

            # W&B の動画形式に合わせ、軸を [時間, チャネル, 高さ, 幅] に並べ替える。
            frames_predictions = np.transpose(frames_predictions, (0, 3, 1, 2))
            frames_ground_truth = np.transpose(frames_ground_truth, (0, 3, 1, 2))

            video_predictions = wandb.Video(frames_predictions, fps=4)
            video_ground_truth = wandb.Video(frames_ground_truth, fps=4)

            wandb_logger = trainer.logger
            wandb_logger.experiment.log(
                {"pyvista_predictions_video": video_predictions}
            )
            wandb_logger.experiment.log(
                {"pyvista_ground_truth_video": video_ground_truth}
            )

    def _convert_to_pyvista_mesh(self, graph: Data, feature_names: List[str] = None) -> pv.PolyData:
        """グラフを PyVista のメッシュに変換し、描画用の特徴量を付ける。"""
        mesh = convert_to_pyvista_mesh(graph=graph, add_all_data=True, feature_names=feature_names)

        return mesh

    def _generate_pyvista_image(self, predicted_mesh: pv.PolyData, feature_names: List[str] = None):
        """物理量を色で表したメッシュを画面に出さずに描画し、画像を返す。"""
        plotter = pv.Plotter(off_screen=True)
        
        # 速度の大きさを優先し、なければ最初の特徴量を描画する。
        target_scalar = "Velocity_Magnitude" if "Velocity_Magnitude" in predicted_mesh.point_data else (feature_names[0] if feature_names else "x0")

        plotter.add_mesh(predicted_mesh, scalars=target_scalar, label=target_scalar, opacity=0.8)
        plotter.add_legend()
        
        img = plotter.screenshot(return_img=True)
        plotter.close()
        return img
