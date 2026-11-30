import math
import random
from functools import partial
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch_geometric.transforms as T
from scipy.spatial import cKDTree
from torch_geometric.data import Batch, Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_undirected

from graphphysics.utils.nodetype import NodeType


def add_edge_features() -> List[Callable[[Data], Data]]:
    """エッジごとに相対位置とユークリッド距離を追加する変換を返す。"""
    return [T.Cartesian(norm=False), T.Distance(norm=False)]


def add_obstacles_next_pos(
    graph: Data,
    world_pos_index_start: int,
    world_pos_index_end: int,
    node_type_index: int,
) -> Data:
    """障害物の次のフレームへの変位を入力特徴量に追加する。"""
    world_pos = graph.x[:, world_pos_index_start:world_pos_index_end]

    target_world_pos = graph.y[:, world_pos_index_start:world_pos_index_end]

    obstacle_displacement = target_world_pos - world_pos

    # 設定のノード種別列は変位挿入後の位置を指すため、挿入前の列に戻す。
    displacement_width = world_pos_index_end - world_pos_index_start
    raw_node_type_index = node_type_index
    if node_type_index >= world_pos_index_end:
        raw_node_type_index -= displacement_width
    node_type = graph.x[:, raw_node_type_index]

    # 障害物以外には平均変位を入れる。障害物がなければ全ノードをゼロにする。
    obstacle_mask = node_type == NodeType.OBSTACLE
    if obstacle_mask.any():
        obstacle_displacement[~obstacle_mask] = obstacle_displacement[obstacle_mask].mean(dim=0)
    else:
        obstacle_displacement.zero_()

    graph.x = torch.cat(
        [graph.x[:, :world_pos_index_end], obstacle_displacement, graph.x[:, world_pos_index_end:]],
        dim=1,
    )
    return graph


def insert_mesh_pos(graph: Data, index: int) -> Data:
    """指定の列位置にメッシュ座標を挿入する。"""
    graph.x = torch.cat([graph.x[:, :index], graph.pos.to(graph.x), graph.x[:, index:]], dim=1)
    return graph


def add_world_edges(
    graph: Data,
    world_pos_index_start: int,
    world_pos_index_end: int,
    node_type_index: int,
    radius: float = 0.03,
) -> Data:
    """指定半径内にある障害物と流体ノードの間に、双方向のエッジを追加する。"""

    # KD 木で半径内のノードペアを求める。
    world_pos = graph.x[:, world_pos_index_start:world_pos_index_end]
    tree = cKDTree(world_pos.detach().cpu().numpy())
    pairs = tree.query_pairs(radius, output_type="ndarray")
    added_edges = torch.as_tensor(pairs.T, dtype=torch.long, device=graph.x.device)

    type = graph.x[:, node_type_index]

    m1 = torch.gather(type, -1, added_edges[0]) == NodeType.OBSTACLE
    m2 = torch.gather(type, -1, added_edges[1]) == NodeType.NORMAL
    mask1 = torch.logical_and(m1, m2)

    m1 = torch.gather(type, -1, added_edges[0]) == NodeType.NORMAL
    m2 = torch.gather(type, -1, added_edges[1]) == NodeType.OBSTACLE
    mask2 = torch.logical_and(m1, m2)

    mask = torch.logical_or(mask1, mask2)
    added_edges = added_edges[:, mask]

    edge_index = torch.cat([added_edges, graph.edge_index], dim=1)
    edge_index = to_undirected(edge_index, num_nodes=graph.num_nodes)

    graph.edge_index = edge_index
    return graph


def add_world_pos_features(
    graph: Data,
    world_pos_index_start: int,
    world_pos_index_end: int,
) -> Data:
    """ワールド座標から相対位置と距離を計算し、エッジ特徴量に加える。"""
    world_pos = graph.x[:, world_pos_index_start:world_pos_index_end]
    senders, receivers = graph.edge_index

    relative_world_pos = world_pos[senders] - world_pos[receivers]
    relative_world_pos_norm = torch.norm(relative_world_pos, p=2, dim=-1, keepdim=True)

    world_features = torch.cat([relative_world_pos, relative_world_pos_norm], dim=-1)
    graph.edge_attr = world_features if graph.edge_attr is None else torch.cat(
        [graph.edge_attr, world_features.to(graph.edge_attr)], dim=-1,
    )

    return graph


def add_noise(
    graph: Data,
    noise_index_start: Union[int, List[int]],
    noise_index_end: Union[int, List[int]],
    noise_scale: Union[float, List[float]],
    node_type_index: int,
    t: Optional[float] = None,
) -> Data:
    """学習入力の指定列にガウスノイズを加える。境界ノードの値は保つ。"""
    if isinstance(noise_index_start, int):
        noise_index_start = [noise_index_start]
    if isinstance(noise_index_end, int):
        noise_index_end = [noise_index_end]

    # 標準偏差が単一値なら、指定した全範囲に同じ値を使う。
    if isinstance(noise_scale, (float, int)):
        noise_scale = [noise_scale] * len(noise_index_start)

    if len(noise_index_start) != len(noise_index_end):
        raise ValueError("noise_index_start と noise_index_end の長さは同じである必要があります。")
    if len(noise_scale) != len(noise_index_start):
        raise ValueError("noise_scale はインデックスリストと同じ長さである必要があります。")

    node_type = graph.x[:, node_type_index]

    mask = node_type != NodeType.NORMAL

    for start, end, scale in zip(noise_index_start, noise_index_end, noise_scale):
        feature = graph.x[:, start:end]

        # 進捗 t を指定した場合は、コサイン式でノイズ量を調整する。
        scale_ = 10 * scale * (1 + math.cos(t * math.pi)) if t is not None else scale

        noise = torch.randn_like(feature) * scale_

        noise[mask] = 0

        graph.x[:, start:end] = feature + noise

    return graph


def compute_min_distance_to_type(
    graph: Data, target_type: NodeType, node_types: torch.Tensor
):
    """各ノードから指定種別への最短距離を返す。該当ノードがなければ無限大を返す。"""
    pos = graph.pos
    target_pos = pos[node_types.to(pos.device).reshape(-1) == target_type]
    if target_pos.shape[0] == 0:
        return pos.new_full((pos.shape[0],), float("inf"))
    tree = cKDTree(target_pos.detach().cpu().double().numpy())
    _, nearest = tree.query(pos.detach().cpu().double().numpy())
    indices = torch.as_tensor(nearest, device=pos.device)
    return torch.linalg.vector_norm(pos - target_pos[indices], dim=-1)


class Random3DRotate(BaseTransform):
    """3 次元座標と、指定した入力・教師値のベクトル列を同じ角度で回転する。"""
    def __init__(
        self,
        feature_indices: Optional[List[Tuple[int, int]]] = None,
        target_indices: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        self.feature_indices = feature_indices or []
        self.target_indices = target_indices or []
        for start_idx, end_idx in self.feature_indices + self.target_indices:
            if start_idx < 0 or end_idx - start_idx != 3:
                raise ValueError("回転対象には3成分の列範囲を指定してください。")

    def _get_random_angles(self):
        """3 軸の回転角をラジアンで返す。"""
        angles = [random.uniform(-180, 180) for _ in range(3)]
        return [math.radians(angle) for angle in angles]

    def _build_rotation_matrix(self, alpha, beta, gamma):
        """3 軸の回転角から 3×3 の回転行列を作る。"""
        cos_a, sin_a = math.cos(alpha), math.sin(alpha)
        cos_b, sin_b = math.cos(beta), math.sin(beta)
        cos_g, sin_g = math.cos(gamma), math.sin(gamma)

        matrix = [
            [
                cos_a * cos_b,
                cos_a * sin_b * sin_g + sin_a * cos_g,
                -cos_a * sin_b * cos_g + sin_a * sin_g,
            ],
            [
                -sin_a * cos_b,
                -sin_a * sin_b * sin_g + cos_a * cos_g,
                sin_a * sin_b * cos_g + cos_a * sin_g,
            ],
            [sin_b, -cos_b * sin_g, cos_b * cos_g],
        ]

        return torch.tensor(matrix)

    def _rotate_features(self, x: torch.Tensor, matrix: torch.Tensor, indices) -> torch.Tensor:
        """指定範囲のベクトル列だけを回転する。"""
        rotated = x.clone()
        for start_idx, end_idx in indices:
            if end_idx > x.shape[-1]:
                raise ValueError("回転対象の列範囲がテンソルの幅を超えています。")
            feat = x[:, start_idx:end_idx]
            rotated[:, start_idx:end_idx] = feat @ matrix.to(feat)
        return rotated

    def forward(self, data: Union[Data, Batch]) -> Union[Data, Batch]:
        alpha, beta, gamma = self._get_random_angles()
        rotation_matrix = self._build_rotation_matrix(alpha, beta, gamma)

        if hasattr(data, "pos") and data.pos is not None:
            pos = data.pos.view(-1, 1) if data.pos.dim() == 1 else data.pos
            if pos.size(-1) != 3:
                raise ValueError("Node positions must be 3-dimensional")
            data.pos = pos @ rotation_matrix.to(pos.device, pos.dtype)

        if hasattr(data, "x") and data.x is not None and self.feature_indices:
            data.x = self._rotate_features(data.x, rotation_matrix, self.feature_indices)

        if data.y is not None and self.target_indices:
            data.y = self._rotate_features(data.y, rotation_matrix, self.target_indices)

        return data


class GraphPreprocessing:
    """グラフの接続を準備し、接続が確定してからエッジ特徴量を計算する。"""

    def __init__(self, topology_transforms, edge_transforms):
        self.prepare_topology = T.Compose(topology_transforms)
        self.prepare_edge_features = T.Compose(edge_transforms)

    def __call__(self, graph: Data) -> Data:
        return self.prepare_edge_features(self.prepare_topology(graph))


def build_preprocessing(
    noise_parameters: Optional[dict] = None,
    world_pos_parameters: Optional[dict] = None,
    add_edges_features: bool = True,
    extra_node_features: Optional[
        Union[Callable[[Data], Data], List[Callable[[Data], Data]]]
    ] = None,
    extra_edge_features: Optional[
        Union[Callable[[Data], Data], List[Callable[[Data], Data]]]
    ] = None,
) -> GraphPreprocessing:
    """ノード・接続の前処理と、エッジ特徴量の生成を組み立てる。"""
    preprocessing: List[Callable[[Data], Data]] = []
    edge_transforms: List[Callable[[Data], Data]] = []

    # 後続の変換が参照する入力列を、先にカスタム処理でそろえる。
    if extra_node_features is not None:
        if not isinstance(extra_node_features, list):
            extra_node_features = [extra_node_features]
        preprocessing.extend(extra_node_features)

    # ワールド座標の取得方法を選び、空間的に近いノードを接続する。
    if world_pos_parameters is not None:
        start = world_pos_parameters["world_pos_index_start"]
        end = world_pos_parameters["world_pos_index_end"]
        source = world_pos_parameters.get("source", "features")
        if source == "features":
            preprocessing.append(partial(
                add_obstacles_next_pos,
                world_pos_index_start=start,
                world_pos_index_end=end,
                node_type_index=world_pos_parameters["node_type_index"],
            ))
        elif source == "mesh":
            preprocessing.append(partial(insert_mesh_pos, index=start))
        else:
            raise ValueError(f"未知の world_pos_parameters.source です: {source!r}")
        preprocessing.extend(
            [
                T.FaceToEdge(remove_faces=False),
                partial(
                    add_world_edges,
                    world_pos_index_start=start,
                    world_pos_index_end=end,
                    node_type_index=world_pos_parameters["node_type_index"],
                    radius=world_pos_parameters.get("radius", 0.03),
                ),
            ]
        )
        if add_edges_features:
            edge_transforms.append(partial(
                add_world_pos_features,
                world_pos_index_start=start,
                world_pos_index_end=end,
            ))
    else:
        preprocessing.append(T.FaceToEdge(remove_faces=False))
        if add_edges_features:
            edge_transforms.extend(add_edge_features())

    # ノイズの列番号は、特徴量を追加した後の並びに対応する。
    if noise_parameters is not None:
        add_noise_transform = partial(
            add_noise,
            noise_index_start=noise_parameters["noise_index_start"],
            noise_index_end=noise_parameters["noise_index_end"],
            noise_scale=noise_parameters["noise_scale"],
            node_type_index=noise_parameters["node_type_index"],
        )
        preprocessing.append(add_noise_transform)

    # 幾何特徴量の後にカスタムエッジ特徴量を追加する。
    if extra_edge_features is not None:
        if not isinstance(extra_edge_features, list):
            extra_edge_features = [extra_edge_features]
        edge_transforms.extend(extra_edge_features)

    return GraphPreprocessing(preprocessing, edge_transforms)
