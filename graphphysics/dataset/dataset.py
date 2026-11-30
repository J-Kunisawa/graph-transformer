import json
import math
from abc import ABC, abstractmethod
from bisect import bisect_right
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch_geometric.transforms as T
from loguru import logger
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import add_random_edge, subgraph

from graphphysics.dataset.preprocessing import GraphPreprocessing, add_edge_features, add_world_pos_features
from graphphysics.utils.torch_graph import (
    MeshData,
    compute_k_hop_edge_index,
    create_subgraphs,
    get_masked_indexes,
)


class BaseDataset(Dataset, ABC):
    """HDF5 と XDMF のデータセットで、フレームの索引とグラフの前処理を共通化する。"""
    def __init__(
        self,
        meta_path: str,
        targets: list[str],
        preprocessing: Optional[Callable[[Data], Data]] = None,
        masking_ratio: Optional[float] = None,
        khop: int = 1,
        new_edges_ratio: float = 0,
        add_edge_features: bool = True,
        use_previous_data: bool = False,
        world_pos_parameters: Optional[dict] = None,
        use_partitioning: bool = False,
        num_partitions: Optional[int] = None,
        max_nodes_per_partition: Optional[int] = None,
    ):
        with open(meta_path, "r") as fp:
            meta = json.load(fp)

        # データローダーのワーカー内では CPU で前処理し、バッチのデバイス転送は呼び出し側で行う。
        self.device = torch.device("cpu")

        self.meta: Dict[str, Any] = meta

        # 予測対象には、メタデータで動的と定義されたフィールドを指定する。
        if targets is None or len(targets) == 0:
            raise ValueError("少なくとも1つのターゲット（予測対象）を指定する必要があります。")
        for target in targets:
            if target not in self.meta["features"]:
                raise ValueError(f"ターゲット {target} が利用可能なフィールド（特徴量）に見つかりません。")
            if self.meta["features"][target]["type"] != "dynamic":
                raise ValueError(f"ターゲット {target} は時間変化する動的（dynamic）フィールドではありません。")
        self.targets = targets

        self.trajectory_length: int = self.meta["trajectory_length"]
        self.num_trajectories: Optional[int] = None
        
        # K-hop の接続だけを軌跡ごとにキャッシュし、エッジ特徴量はフレームごとに計算する。
        self._khop_cache: Dict[int, Tuple[int, torch.Tensor, torch.Tensor]] = {}

        self.preprocessing = preprocessing
        self.masking_ratio = masking_ratio
        self.khop = khop
        self.new_edges_ratio = new_edges_ratio
        self.add_edge_features = add_edge_features
        self.use_previous_data = use_previous_data
        
        self.use_partitioning = use_partitioning

        if use_partitioning:
            # 分割数と分割あたりの最大ノード数は同時に指定できない。
            if num_partitions is not None and max_nodes_per_partition is not None:
                raise ValueError(
                    "'num_partitions'（分割数）か 'max_nodes_per_partition'（最大ノード数）のどちらか一方のみを指定してください。"
                )
            if num_partitions is None and max_nodes_per_partition is None:
                raise ValueError(
                    "'use_partitioning'がTrueの場合、'num_partitions' か 'max_nodes_per_partition' を指定する必要があります。"
                )

        self.num_partitions = num_partitions
        self.max_nodes_per_partition = max_nodes_per_partition
        
        # 各軌跡の分割に含まれる元のノード番号を保持する。
        self.partitions_node_ids_cache: Dict[int, List[torch.Tensor]] = {}
        self.partitions_per_trajectory: Dict[int, int] = {}
        
        # 累積サンプル数を使い、通し番号から軌跡を特定する。
        self.cumulative_samples: List[int] = [0]
        self._size_dataset = 0
        self._len_dataset = 0

        # ワールド座標を格納する入力列の範囲。
        self.world_pos_index_start = None
        self.world_pos_index_end = None
        if world_pos_parameters is not None:
            self.world_pos_index_start = world_pos_parameters.get("world_pos_index_start")
            self.world_pos_index_end = world_pos_parameters.get("world_pos_index_end")

    @property
    def size_dataset(self) -> int:
        """シミュレーションの軌跡数を返す。"""
        return self._size_dataset

    @abstractmethod
    def _build_index_map(self):
        """各軌跡のサンプル範囲を登録する。"""
        raise NotImplementedError

    def _get_indices(self, index: int) -> Tuple[int, int, int]:
        """サンプルの通し番号を、軌跡・フレーム・分割の各番号に変換する。"""
        traj_index = bisect_right(self.cumulative_samples, index) - 1

        local_index = index - self.cumulative_samples[traj_index]
        num_partitions = self.partitions_per_trajectory[traj_index]

        # 各フレームの分割を順に並べているため、商がフレーム番号、余りが分割番号になる。
        frame_in_traj = local_index // num_partitions
        subgraph_idx = local_index % num_partitions
        
        # 履歴を使う場合は、前フレームのない先頭を飛ばす。
        frame = frame_in_traj + int(self.use_previous_data)
        
        return traj_index, frame, subgraph_idx

    def _add_traj_to_index_map(self, traj_index: int, num_nodes: int):
        """軌跡の分割数とサンプル数を計算し、累積索引に追加する。"""
        if self.use_partitioning:
            if self.num_partitions is not None:
                num_partitions = self.num_partitions
            else:
                num_partitions = math.ceil(num_nodes / self.max_nodes_per_partition)
        else:
            num_partitions = 1

        self.partitions_per_trajectory[traj_index] = num_partitions
        
        # 次のフレームを教師値に使うため末尾を除く。履歴が必要な場合は先頭も除く。
        num_valid_frames = self.trajectory_length - 1 - int(self.use_previous_data)

        total_samples_in_traj = num_valid_frames * num_partitions
        
        self._len_dataset += total_samples_in_traj
        self.cumulative_samples.append(self._len_dataset)

    def __len__(self) -> int:
        return self._len_dataset

    @abstractmethod
    def __getitem__(self, index: int) -> Data:
        """指定されたサンプルのグラフを返す。"""
        raise NotImplementedError

    def _prepare_graph(self, graph: Data, traj_index: int) -> Data:
        preprocessing = self.preprocessing
        if isinstance(preprocessing, GraphPreprocessing):
            graph = preprocessing.prepare_topology(graph)
        elif preprocessing is not None:
            graph = preprocessing(graph)

        original_edges = graph.edge_index
        graph = self._apply_k_hop(graph, traj_index)
        graph = self._add_random_edges(graph)
        topology_changed = graph.edge_index is not original_edges and not torch.equal(
            graph.edge_index, original_edges,
        )
        if topology_changed and graph.edge_attr is not None:
            if self.add_edge_features:
                raise ValueError("エッジ拡張と併用する特徴量は extra_edge_features で指定してください。")
            graph.edge_attr = None

        if isinstance(preprocessing, GraphPreprocessing):
            graph = preprocessing.prepare_edge_features(graph)
        elif self.add_edge_features and graph.edge_attr is None and graph.edge_index is not None:
            if self.world_pos_index_start is None:
                graph = T.Compose(add_edge_features())(graph)
            else:
                graph = add_world_pos_features(graph, self.world_pos_index_start, self.world_pos_index_end)

        if not self.add_edge_features:
            graph.edge_attr = None
        if graph.edge_index is not None:
            graph.edge_index = graph.edge_index.long()
        return graph

    def _add_random_edges(self, graph: Data) -> Data:
        """既存エッジ数に対する指定割合で、離れたノード間に無向エッジを追加する。"""
        new_edges_ratio = self.new_edges_ratio
        if new_edges_ratio <= 0.0 or new_edges_ratio > 1.0:
            return graph
            
        edge_index = getattr(graph, "edge_index", None)
        if edge_index is None:
            logger.warning(
                "ランダムエッジを追加しようとしていますが、グラフにエッジ(edge_index)が存在しません。"
            )
            return graph

        graph.edge_index, _ = add_random_edge(
            edge_index, p=new_edges_ratio, num_nodes=graph.num_nodes, force_undirected=True,
        )
        return graph

    def _apply_k_hop(self, graph: Data, traj_index: int) -> Data:
        """K-hop 以内のノードを接続する。ノード数と接続が同じ場合はキャッシュを再利用する。"""
        if self.khop <= 1:
            return graph
        edges = graph.edge_index
        if edges is None:
            raise ValueError("K-hop の計算には edge_index が必要です。")
        cached = self._khop_cache.get(traj_index)
        if cached is not None and cached[0] == graph.num_nodes and torch.equal(edges, cached[1]):
            graph.edge_index = cached[2].clone()
        else:
            graph.edge_index = compute_k_hop_edge_index(edges, self.khop, graph.num_nodes)
            self._khop_cache[traj_index] = (graph.num_nodes, edges.clone(), graph.edge_index.clone())
        return graph

    def _apply_partition(self, graph: Data, node_ids: torch.Tensor):
        """指定ノードと、その中に収まるエッジ・セルを抽出する。"""
        node_ids, _ = node_ids.sort()
        x = graph.x[node_ids]
        y = graph.y[node_ids]
        pos = graph.pos[node_ids]

        # 分割内のエッジだけを残し、ノード番号を 0 始まりに振り直す。
        edge_index, edge_attr = subgraph(
            subset=node_ids,
            edge_index=graph.edge_index,
            edge_attr=graph.edge_attr,
            relabel_nodes=True,
            num_nodes=graph.num_nodes,
        )

        sub_graph = MeshData(
            x=x,
            y=y,
            pos=pos,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=x.size(0),
            traj_index=graph.traj_index,
        )
        local_ids = node_ids.new_full((graph.num_nodes,), -1)
        local_ids[node_ids] = torch.arange(node_ids.numel(), device=node_ids.device)
        for key in ("face", "tetra"):
            if key in graph:
                cells = local_ids[graph[key]]
                sub_graph[key] = cells[:, (cells >= 0).all(dim=0)]
        return sub_graph

    def _get_partition(self, graph, traj_index, subgraph_idx):
        """初回にメッシュを分割し、以降は同じノード集合を使って部分グラフを切り出す。"""
        num_partitions = self.partitions_per_trajectory[traj_index]
        if num_partitions != 1:
            if traj_index not in self.partitions_node_ids_cache:
                self.partitions_node_ids_cache[traj_index] = create_subgraphs(graph, num_partitions)

            partitioned_node_ids = self.partitions_node_ids_cache[traj_index][
                subgraph_idx
            ].to(self.device)
            graph = self._apply_partition(graph, partitioned_node_ids)

        return graph

    def _get_masked_indexes(self, graph: Data) -> Optional[torch.Tensor]:
        """マスキングが有効なら、グラフに残すノードの番号を返す。"""
        if self.masking_ratio is not None:
            selected_indices = get_masked_indexes(graph, self.masking_ratio)
            return selected_indices
        else:
            return None

class MultiStepDataset(TorchDataset):
    """同じ軌跡・同じメッシュ分割の連続フレームを、複数ステップ学習用に返す。"""

    def __init__(self, dataset: BaseDataset, steps: int):
        if steps < 2:
            raise ValueError("multi-step学習のstepsは2以上である必要があります。")
        if dataset.masking_ratio is not None:
            raise ValueError("multi-step学習とノードマスキングの併用は未対応です。")
        self.dataset = dataset
        self.steps = int(steps)
        self._start_indices: List[Tuple[int, int]] = []
        for traj_index in range(dataset.size_dataset):
            start = dataset.cumulative_samples[traj_index]
            end = dataset.cumulative_samples[traj_index + 1]
            num_partitions = dataset.partitions_per_trajectory[traj_index]
            valid_frames = (end - start) // num_partitions
            num_starts = valid_frames - self.steps + 1
            for frame in range(max(0, num_starts)):
                for partition in range(num_partitions):
                    sample_index = start + frame * num_partitions + partition
                    self._start_indices.append((sample_index, num_partitions))
        if not self._start_indices:
            raise ValueError(
                f"steps={self.steps}を満たす連続フレームがデータセットにありません。"
            )

    def __len__(self) -> int:
        return len(self._start_indices)

    def __getitem__(self, index: int) -> List[Data]:
        start, stride = self._start_indices[index]
        samples = [self.dataset[start + step * stride] for step in range(self.steps)]
        if any(not isinstance(sample, Data) for sample in samples):
            raise TypeError("multi-step学習ではDatasetがDataを返す必要があります。")
        return samples

    @property
    def type(self) -> str:
        return self.dataset.type

    @property
    def trajectory_length(self) -> int:
        return self.dataset.trajectory_length

    @property
    def dt(self) -> float:
        return self.dataset.dt

    @property
    def size_dataset(self) -> int:
        return self.dataset.size_dataset
