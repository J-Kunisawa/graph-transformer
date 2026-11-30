import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from loguru import logger
from torch_geometric.data import Data

from graphphysics.models.layers import Normalizer
from graphphysics.utils.nodetype import NodeType


class Simulator(nn.Module):
    """モデルへの入出力を標準化し、予測を元の物理単位に戻す。"""

    def __init__(
        self,
        node_input_size: int,
        edge_input_size: int,
        output_size: int,
        feature_index_start: int,
        feature_index_end: int,
        output_index_start: int,
        output_index_end: int,
        node_type_index: int,
        model: nn.Module,
        device: torch.device,
        model_dir: str = "checkpoint/simulator.pth",
        direct_output_indices: tuple[int, ...] | list[int] = (),
    ):
        """特徴量の列範囲と標準化の次元を設定する。
        feature_index_start/end はモデル入力、output_index_start/end は予測対象の現在値。終了位置は含まない。
        node_type_index はノード種別の列。direct_output_indices は差分ではなく次時刻値を予測する出力列の番号。
        """
        super(Simulator, self).__init__()

        self.node_input_size = node_input_size
        self.edge_input_size = edge_input_size if edge_input_size > 0 else None
        self.output_size = output_size

        self.feature_index_start = feature_index_start
        self.feature_index_end = feature_index_end
        self.node_type_index = node_type_index

        self.output_index_start = output_index_start
        self.output_index_end = output_index_end
        self.register_buffer(
            "_direct_output_mask",
            torch.zeros(output_size, dtype=torch.bool, device=device),
            persistent=False,
        )
        self.set_direct_output_indices(direct_output_indices)

        self.model_dir = model_dir
        self.model = model.to(device)
        
        # 出力列ごとに、時間差分または次のフレームの値を標準化する。
        self._output_normalizer = Normalizer(
            size=output_size, name="output_normalizer", device=device
        )
        self._node_normalizer = Normalizer(
            size=node_input_size, name="node_normalizer", device=device
        )
        self._edge_normalizer = (
            Normalizer(size=edge_input_size, name="edge_normalizer", device=device)
            if self.edge_input_size is not None
            else None
        )

        self.device = device

    def set_direct_output_indices(self, indices: tuple[int, ...] | list[int]) -> None:
        if not isinstance(indices, (tuple, list)) or any(
            type(index) is not int or not 0 <= index < self.output_size for index in indices
        ):
            raise ValueError("model.direct_output_indices には出力範囲内の整数を指定してください。")
        self.direct_output_indices = tuple(sorted(set(indices)))
        self._direct_output_mask.zero_()
        self._direct_output_mask[list(self.direct_output_indices)] = True

    def check_checkpoint_output_indices(self, saved_indices: tuple[int, ...]) -> None:
        if saved_indices != self.direct_output_indices:
            raise ValueError(
                "チェックポイントと model.direct_output_indices が一致しません。"
                f" チェックポイント: {list(saved_indices)}, 設定: {list(self.direct_output_indices)}。"
                " 学習を再開するには同じ設定を使用し、予測方式を変更するときは新規に学習してください。"
            )

    def _get_output_offset(self, inputs: Data) -> torch.Tensor:
        current = inputs.x[:, self.output_index_start : self.output_index_end]
        if self.direct_output_indices:
            return current.masked_fill(self._direct_output_mask, 0)
        return current

    def _get_target_normalized(
        self, inputs: Data, is_training: bool = True
    ) -> torch.Tensor:
        """差分予測の列は現在値を引いてから標準化する。直接予測の列には次時刻値を使う。"""
        target = inputs.y - self._get_output_offset(inputs)
        return self._output_normalizer(target, is_training)

    def _get_one_hot_type(self, inputs: Data) -> torch.Tensor:
        """ノード種別を NodeType.SIZE 次元のワンホット表現に変換する。"""
        node_type = inputs.x[:, self.node_type_index]
        return torch.nn.functional.one_hot(
            node_type.long(), NodeType.SIZE
        )

    def _build_node_features(
        self, inputs: Data, one_hot_type: torch.Tensor
    ) -> torch.Tensor:
        """指定範囲の入力列に、ノード種別のワンホット表現を連結する。"""
        features = inputs.x[:, self.feature_index_start : self.feature_index_end]
        node_features = torch.cat([features, one_hot_type], dim=1)

        return node_features

    def _build_input_graph(
        self, inputs: Data, is_training: bool
    ) -> Tuple[Data, torch.Tensor]:
        """入力と教師値を標準化し、モデルに渡すグラフを作る。"""
        target_normalized = self._get_target_normalized(inputs, is_training)
        
        one_hot_type = self._get_one_hot_type(inputs)
        node_features = self._build_node_features(inputs, one_hot_type)

        node_features_normalized = self._node_normalizer(node_features, is_training)

        if self._edge_normalizer is not None:
            edge_attr = self._edge_normalizer(inputs.edge_attr, is_training)
        else:
            edge_attr = inputs.edge_attr

        graph = Data(
            x=node_features_normalized,
            pos=inputs.pos,
            edge_attr=edge_attr,
            edge_index=inputs.edge_index,
            node_type=inputs.x[:, self.node_type_index].long(),
        )
        # バッチ境界を保持し、異なるグラフ間にエッジを追加しないようにする。
        input_batch = getattr(inputs, "batch", None)
        if input_batch is not None:
            graph.batch = input_batch

        return graph, target_normalized

    def build_outputs(self, inputs: Data, network_output: torch.Tensor) -> torch.Tensor:
        """予測を元の単位に戻し、差分予測の列に現在値を足す。"""
        prediction = self._output_normalizer.inverse(network_output)
        return self._get_output_offset(inputs) + prediction

    def forward(
        self, inputs: Data
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """正規化済みの予測値と教師値を返す。
        評価時は第 3 要素に元の単位での予測も返す。学習時は None。
        """
        graph, target_normalized = self._build_input_graph(
            inputs=inputs, is_training=self.training
        )
        
        network_output = self.model(graph)

        if self.training:
            return network_output, target_normalized, None
        else:
            outputs = self.build_outputs(inputs=inputs, network_output=network_output)
            return network_output, target_normalized, outputs

    def freeze_all(self) -> None:
        """内部モデルの全パラメータを固定する。"""
        for param in self.model.parameters():
            param.requires_grad = False

    def load_checkpoint(self, ckpdir: Optional[str] = None) -> None:
        """チェックポイントを読み、予測方式を照合してからモデルと正規化の状態を復元する。"""
        if ckpdir is None:
            ckpdir = self.model_dir
            
        checkpoint = torch.load(ckpdir, map_location=self.device)
        self.check_checkpoint_output_indices(tuple(checkpoint.get("direct_output_indices", ())))
        
        self.load_state_dict(checkpoint["model"])

        # 状態辞書とは別に保存した正規化の設定と統計量も復元する。
        normalizer_keys = ["_output_normalizer", "_node_normalizer", "_edge_normalizer"]
        for key in normalizer_keys:
            normalizer_state = checkpoint.get(key, {})
            normalizer = getattr(self, key, None)
            if normalizer and normalizer_state:
                for attr_name, value in normalizer_state.items():
                    setattr(normalizer, attr_name, value)

        logger.success(f"Simulatorモデルがチェックポイントのロードに成功しました: {ckpdir}")

    def save_checkpoint(self, savedir: Optional[str] = None) -> None:
        """モデル、予測方式、標準化の統計量をチェックポイントに保存する。"""
        if savedir is None:
            savedir = self.model_dir

        os.makedirs(os.path.dirname(savedir), exist_ok=True)

        model_state = self.state_dict()
        output_normalizer_state = self._output_normalizer.get_variable()
        node_normalizer_state = self._node_normalizer.get_variable()
        edge_normalizer_state = (
            self._edge_normalizer.get_variable() if self._edge_normalizer else None
        )

        to_save = {
            "model": model_state,
            "direct_output_indices": self.direct_output_indices,
            "_output_normalizer": output_normalizer_state,
            "_node_normalizer": node_normalizer_state,
            "_edge_normalizer": edge_normalizer_state,
        }

        torch.save(to_save, savedir)
        logger.success(f"Simulatorモデルがチェックポイントの保存に成功しました: {savedir}")
