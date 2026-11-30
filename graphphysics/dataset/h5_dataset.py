from collections import OrderedDict
from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
from loguru import logger
from torch.utils.data import get_worker_info
from torch_geometric.data import Data

from graphphysics.dataset.dataset import BaseDataset
from graphphysics.utils.hierarchical import (
    get_frame_as_graph,
    get_traj_as_meshes,
    read_h5_metadata,
)

try:
    import h5py
except ImportError as exc:
    raise RuntimeError("H5Datasetを使用するにはh5pyが必要です") from exc


class H5Dataset(BaseDataset):
    """HDF5 の時系列メッシュを読み込み、学習用のグラフとして返す。"""
    def __init__(
        self,
        h5_path: str,
        meta_path: str,
        targets: list[str] = None,
        preprocessing: Optional[Callable[[Data], Data]] = None,
        masking_ratio: Optional[float] = None,
        khop: int = 1,
        new_edges_ratio: float = 0,
        add_edge_features: bool = True,
        use_previous_data: bool = False,
        world_pos_parameters: Optional[dict] = None,
        cache_size: int = 8,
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
            world_pos_parameters=world_pos_parameters,
            use_partitioning=use_partitioning,
            num_partitions=num_partitions,
            max_nodes_per_partition=max_nodes_per_partition,
        )

        self.type = "h5"
        self.h5_path = h5_path
        self.meta_path = meta_path
        
        # 軌跡キャッシュの件数上限。フレームキャッシュにはこの 2 倍を保持する。
        self.cache_size = cache_size

        self.dt = self.meta["dt"]
        if self.dt == 0:
            self.dt = 1
            logger.warning(
                "データセットのタイムステップ(dt)が0に設定されています。xdmf形式で保存できるよう dt=1 にフォールバックします。"
            )

        (
            self.datasets_index,  # HDF5 内の軌跡キー
            self._size_dataset,
            self.meta,
        ) = read_h5_metadata(dataset_path=h5_path, meta_path=meta_path)

        # データローダーの各ワーカーで、専用の HDF5 ハンドルを開く。
        self._file_handles: dict[str, h5py.File] = {}
        
        # 最後に使った項目を末尾に移し、上限を超えたら先頭から破棄する。
        self._trajectory_cache: OrderedDict[str, dict] = OrderedDict()
        # ノイズやランダムエッジを適用する前のグラフを保持する。
        self._frame_cache: OrderedDict[tuple[str, int], Data] = OrderedDict()
        
        self._build_index_map()

    def _build_index_map(self):
            """各軌跡のノード数を読み、サンプル範囲を登録する。"""
            handle = self._get_file_handle()
            for traj_index, traj_name in enumerate(self.datasets_index):
                num_nodes = handle[traj_name]["mesh_pos"].shape[-2]
                self._add_traj_to_index_map(traj_index, num_nodes)

            # 初期化で開いたハンドルを閉じ、ワーカーに持ち越さない。
            self._close_file_handles()
            
    def _close_file_handles(self):
        """開いている HDF5 ハンドルを閉じて一覧を空にする。"""
        handles = getattr(self, "_file_handles", {})
        for handle in handles.values():
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        handles.clear()

    def _get_file_handle(self) -> h5py.File:
        """現在のワーカー用の読み取り専用ハンドルを返す。"""
        worker_info = get_worker_info()
        worker_id = str(worker_info.id) if worker_info is not None else "main"
        handle = self._file_handles.get(worker_id)
        
        if handle is None:
            handle = h5py.File(self.h5_path, "r")
            self._file_handles[worker_id] = handle
        return handle

    def _get_trajectory(self, traj_number: str) -> dict:
        """指定の軌跡をキャッシュから取得し、初回は HDF5 から読み込む。"""
        cached = self._trajectory_cache.get(traj_number)
        if cached is not None:
            self._trajectory_cache.move_to_end(traj_number)
            return cached

        file_handle = self._get_file_handle()
        trajectory = get_traj_as_meshes(
            file_handle=file_handle, traj_number=traj_number, meta=self.meta
        )
        
        self._trajectory_cache[traj_number] = trajectory
        if len(self._trajectory_cache) > self.cache_size:
            self._trajectory_cache.popitem(last=False)
        return trajectory

    def _cache_graph(
        self,
        key: tuple[str, int],
        graph: Data,
    ) -> None:
        """前処理前のグラフをキャッシュに登録する。"""
        self._frame_cache[key] = graph
        self._frame_cache.move_to_end(key)
        
        if len(self._frame_cache) > self.cache_size * 2:
            self._frame_cache.popitem(last=False)
        return None

    def _build_node_features(self, traj: dict, frame: int) -> torch.Tensor:
        """指定フレームの物理量、ノード種別、時刻を入力列にまとめる。"""
        time = frame * self.meta.get("dt", 1)

        point_data = {
            key: (traj[key][frame] if traj[key].ndim > 1 else traj[key])
            for key in traj.keys()
            if key not in ["mesh_pos", "cells", "node_type"]
        }
        # ノード種別は全フレーム共通として扱う。
        point_data["node_type"] = traj["node_type"][0]

        arrays = []
        for data in point_data.values():
            arr = data
            if arr.ndim == 1:
                arr = arr[:, None]  # スカラーを列ベクトルにする。
            arrays.append(arr.astype(np.float32))

        if arrays:
            node_features = np.concatenate(arrays, axis=1)
        else:
            node_features = np.zeros((traj["mesh_pos"].shape[-2], 0), dtype=np.float32)

        time_column = np.full((node_features.shape[0], 1), time, dtype=np.float32)
        node_features = np.concatenate([node_features, time_column], axis=1)

        return torch.from_numpy(node_features)

    def _get_processed_graph(
        self,
        traj_index: int,
        frame: int,
    ) -> Tuple[Data, Optional[torch.Tensor]]:
        """フレームのグラフを取得し、アクセスのたびに前処理を適用する。"""
        traj_number = self.datasets_index[traj_index]
        cache_key = (traj_number, frame)

        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            self._frame_cache.move_to_end(cache_key)
            base_graph = cached
        else:
            traj = self._get_trajectory(traj_number)

            base_graph = get_frame_as_graph(
                traj=traj,
                frame=frame,
                meta=self.meta,
                targets=self.targets,
                frame_target=frame + 1,  # 教師値には次のフレームの物理量を使う。
            )

            # 履歴を使う前処理のために、前フレームの入力を保持する。
            if self.use_previous_data:
                previous_features = self._build_node_features(traj, frame - 1)
                base_graph.previous_data = previous_features

            self._cache_graph(cache_key, base_graph)

        # 入力を書き換える前処理からキャッシュを保護する。
        graph = base_graph.clone()
        graph = self._prepare_graph(graph, traj_index)
        for key in ("previous_data", "next_data"):
            if key in graph:
                del graph[key]
        selected_indices = self._get_masked_indexes(graph)
        return graph, selected_indices

    def __getitem__(self, index: int) -> Union[Data, Tuple[Data, torch.Tensor]]:
        """指定のフレームを返す。マスキングが有効なら、残すノード番号も返す。"""
        traj_index, frame, subgraph_idx = self._get_indices(index)
        graph, selected_indices = self._get_processed_graph(traj_index, frame)

        graph.traj_index = traj_index

        # TODO: マスキングとメッシュ分割の併用に対応する。
        if self.use_partitioning:
            graph = self._get_partition(graph, traj_index, subgraph_idx)

        if selected_indices is not None:
            return graph, selected_indices
        else:
            return graph

    def __del__(self):
        """データセットの破棄時に HDF5 ハンドルを閉じる。"""
        self._close_file_handles()
