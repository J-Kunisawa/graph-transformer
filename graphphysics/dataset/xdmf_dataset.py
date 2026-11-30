import os
from typing import Callable, List, Optional, Tuple, Union

import meshio
import numpy as np
import torch
from loguru import logger
from torch_geometric.data import Data

from graphphysics.dataset.dataset import BaseDataset
from graphphysics.utils.torch_graph import meshdata_to_graph


class XDMFDataset(BaseDataset):
    """XDMF の時系列メッシュを読み込み、学習用のグラフとして返す。"""
    def __init__(
        self,
        xdmf_folder: str,
        meta_path: str,
        targets: list[str] = None,
        preprocessing: Optional[Callable[[Data], Data]] = None,
        masking_ratio: Optional[float] = None,
        khop: int = 1,
        new_edges_ratio: float = 0,
        add_edge_features: bool = True,
        use_previous_data: bool = False,
        use_partitioning: bool = False,
        num_partitions: Optional[int] = None,
        max_nodes_per_partition: Optional[int] = None,
    ):
        super().__init__(
            meta_path=meta_path,
            targets=targets,
            preprocessing=preprocessing,
            masking_ratio=masking_ratio,
            khop=khop,
            new_edges_ratio=new_edges_ratio,
            add_edge_features=add_edge_features,
            use_previous_data=use_previous_data,
            use_partitioning=use_partitioning,
            num_partitions=num_partitions,
            max_nodes_per_partition=max_nodes_per_partition,
        )

        # ワーカー内では CPU を使い、Lightning がメインプロセスでバッチをデバイスに転送する。
        self.type = "xdmf"

        self.dt = self.meta["dt"]
        if self.dt == 0:
            self.dt = 1
            logger.warning(
                "データセットのタイムステップ(dt)が0に設定されています。xdmf形式で保存できるよう dt=1 にフォールバックします。"
            )

        self.xdmf_folder = xdmf_folder
        self.meta_path = meta_path

        # ファイル名でソートし、軌跡の順序を固定する。
        if not os.path.isdir(xdmf_folder):
            raise FileNotFoundError(f"XDMFフォルダが見つかりません: {xdmf_folder}")
        self.file_paths: List[str] = sorted(
            os.path.join(xdmf_folder, filename)
            for filename in os.listdir(xdmf_folder)
            if os.path.isfile(os.path.join(xdmf_folder, filename))
            and filename.endswith(".xdmf")
        )
        if not self.file_paths:
            raise FileNotFoundError(f"XDMFファイルが見つかりません: {xdmf_folder}")
        self._size_dataset = len(self.file_paths)

        self._build_index_map()

    def _build_index_map(self):
        """各 XDMF ファイルのノード数を読み、軌跡ごとのサンプル範囲を登録する。"""
        for traj_index, file_path in enumerate(self.file_paths):
            with meshio.xdmf.TimeSeriesReader(file_path) as reader:
                points, _ = reader.read_points_cells()
                num_nodes = len(points)
            self._add_traj_to_index_map(traj_index, num_nodes)

    def __getitem__(self, index: int) -> Union[Data, Tuple[Data, torch.Tensor]]:
        """指定フレームを読み込んで前処理する。マスキングが有効なら、残すノード番号も返す。"""
        traj_index, frame, subgraph_idx = self._get_indices(index)
        xdmf_file = self.file_paths[traj_index]
        
        # ファイル名の最後のアンダースコア以降をメッシュ ID に使う。
        mesh_id = os.path.splitext(os.path.basename(xdmf_file))[0].rsplit("_", 1)[-1]

        with meshio.xdmf.TimeSeriesReader(xdmf_file) as reader:
            num_steps = reader.num_steps
            # 教師値に次フレームが必要なので、最終フレームは入力に使えない。
            if frame >= num_steps - 1:
                raise IndexError(
                    f"Frame index {frame} out of bounds for trajectory {traj_index} with {num_steps} frames."
                )

            points, cells = reader.read_points_cells()
            
            time, point_data, _ = reader.read_data(frame)
            _, target_point_data, _ = reader.read_data(frame + 1)

            if self.use_previous_data:
                _, previous_data, _ = reader.read_data(frame - 1)

        mesh = meshio.Mesh(points, cells, point_data=point_data)

        # 四面体があれば体積セルを使い、なければ三角形を使う。
        if "tetra" in mesh.cells_dict:
            cells = mesh.cells_dict["tetra"]
        elif "triangle" in mesh.cells_dict:
            cells = mesh.cells_dict["triangle"]
        else:
            raise ValueError(
                "Unsupported cell type. Only 'triangle' and 'tetra' cells are supported."
            )

        # メタデータで指定したフィールドを抽出し、データ型をそろえる。
        point_data = {
            k: np.array(mesh.point_data[k]).astype(self.meta["features"][k]["dtype"])
            for k in self.meta["features"]
            if k in mesh.point_data.keys()
        }

        target_data = {}
        next_data = {}
        for k in self.meta["features"]:
            if k in self.targets:
                target_data[k] = np.array(target_point_data[k]).astype(
                    self.meta["features"][k]["dtype"]
                )
            else:
                # 予測対象外の動的フィールドは、前処理で参照できるように next_data に保持する。
                if (
                    k in target_point_data.keys()
                    and self.meta["features"][k]["type"] == "dynamic"
                ):
                    next_data[k] = np.array(target_point_data[k]).astype(
                        self.meta["features"][k]["dtype"]
                    )

        # スカラー配列をノードごとの列ベクトルにそろえる。
        def _reshape_array(a: dict):
            for k, v in a.items():
                if v.ndim == 1:
                    a[k] = v.reshape(-1, 1)

        _reshape_array(point_data)
        _reshape_array(target_data)

        graph = meshdata_to_graph(
            points=points.astype(np.float32),
            cells=cells,
            point_data=point_data,
            time=time,
            target=target_data,
            id=mesh_id,
            next_data=next_data,
        )

        if self.use_previous_data:
            previous_dict = {
                k: np.array(previous_data[k]).astype(self.meta["features"][k]["dtype"])
                for k in self.meta["features"]
                if k in previous_data.keys()
                and self.meta["features"][k]["type"] == "dynamic"
            }
            _reshape_array(previous_dict)

            # 履歴用の動的フィールドをメタデータ順に結合し、最後に時刻を加える。
            prev_arrays = [arr.astype(np.float32) for arr in previous_dict.values()]
            prev_tensor = torch.from_numpy(np.concatenate(prev_arrays, axis=1))

            prev_time = (frame - 1) * self.dt
            time_col = torch.full((prev_tensor.size(0), 1), prev_time, dtype=torch.float32)
            graph["previous_data"] = torch.cat([prev_tensor, time_col], dim=1)

        graph = graph.to(self.device)

        graph = self._prepare_graph(graph, traj_index)
        selected_indices = self._get_masked_indexes(graph)

        # バッチ化に不要な前後フレームの補助データを、前処理後に取り除く。
        if hasattr(graph, "next_data"):
            del graph.next_data
        if "previous_data" in graph:
            del graph["previous_data"]
        
        graph.traj_index = traj_index

        # TODO: マスキングとメッシュ分割の併用に対応する。
        if self.use_partitioning:
            graph = self._get_partition(graph, traj_index, subgraph_idx)

        if selected_indices is not None:
            return graph, selected_indices
        else:
            return graph
