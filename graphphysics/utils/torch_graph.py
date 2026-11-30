import math
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import torch_geometric.transforms as T
from meshio import Mesh
from torch_geometric.data import Data
from torch_geometric.loader import ClusterData
from torch_geometric.utils import negative_sampling

PARTITION_METHODS = ["metis"]


class MeshData(Data):
    """PyG のバッチ化で四面体セルを列方向に連結し、頂点番号をグラフごとに補正する。"""

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "tetra":
            return -1
        return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        if key == "tetra":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def merge_edge_indices(
    edge_indices: Sequence[Optional[torch.Tensor]], num_nodes: int
) -> torch.Tensor:
    """複数のエッジ配列を結合し、重複する接続を除く。"""
    valid = [edges for edges in edge_indices if edges is not None and edges.numel() > 0]
    if not valid:
        return torch.empty((2, 0), dtype=torch.long)

    device = valid[0].device
    merged = torch.cat([edges.to(device=device, dtype=torch.long) for edges in valid], dim=1)
    values = torch.ones(merged.size(1), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        merged, values, size=(num_nodes, num_nodes), device=device
    ).coalesce().indices()


def _batch_ranges(
    batch: Optional[torch.Tensor], num_nodes: int, device: torch.device
) -> List[tuple[int, int]]:
    """バッチ内のグラフごとに、連続するノード範囲を (start, end) で返す。"""
    if batch is None:
        return [(0, num_nodes)]
    if batch.numel() != num_nodes:
        raise ValueError("batch の要素数は num_nodes と一致する必要があります。")

    batch = batch.to(device=device, dtype=torch.long)
    if batch.numel() > 1 and torch.any(batch[1:] < batch[:-1]):
        raise ValueError("batch はPyG Batchと同様にグラフごとに連続している必要があります。")

    _, counts = torch.unique_consecutive(batch, return_counts=True)
    boundaries = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=device),
            counts.cumsum(dim=0),
        ]
    )
    return [
        (int(boundaries[i].item()), int(boundaries[i + 1].item()))
        for i in range(counts.numel())
    ]


def compute_exact_k_hop_edge_index(
    edge_index: torch.Tensor,
    num_hops: int,
    num_nodes: int,
) -> torch.Tensor:
    """長さ num_hops の経路で結ばれるノード対を、隣接行列のべき乗 A^k で求める。
    Dilated Attention 用の接続を返し、自分自身への接続は除く。
    """
    if num_hops < 1:
        raise ValueError("num_hops は1以上である必要があります。")

    device = edge_index.device
    edge_index = merge_edge_indices([edge_index], num_nodes=num_nodes)
    values = torch.ones(edge_index.size(1), dtype=torch.float32, device=device)
    adjacency = torch.sparse_coo_tensor(
        edge_index, values, size=(num_nodes, num_nodes), device=device
    ).coalesce()
    adjacency_power = adjacency

    for _ in range(num_hops - 1):
        adjacency_power = torch.sparse.mm(adjacency_power, adjacency).coalesce()
        indices = adjacency_power.indices()
        adjacency_power = torch.sparse_coo_tensor(
            indices,
            torch.ones(indices.size(1), dtype=torch.float32, device=device),
            size=(num_nodes, num_nodes),
            device=device,
        ).coalesce()

    indices = adjacency_power.indices()
    without_self_loops = indices[0] != indices[1]
    return indices[:, without_self_loops]


def generate_random_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    ratio: float,
    batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """グラフごとに、既存エッジ数に対する指定割合で無向エッジを無作為に追加する。"""
    if ratio < 0.0 or ratio > 1.0:
        raise ValueError("random edge ratio は0以上1以下である必要があります。")
    if ratio == 0.0 or edge_index.numel() == 0:
        return edge_index.new_empty((2, 0), dtype=torch.long)

    device = edge_index.device
    ranges = _batch_ranges(batch, num_nodes=num_nodes, device=device)
    if batch is not None:
        local_batch = batch.to(device=device, dtype=torch.long)
        if torch.any(local_batch[edge_index[0]] != local_batch[edge_index[1]]):
            raise ValueError("異なるバッチ要素を結ぶ既存エッジは使用できません。")

    generated: List[torch.Tensor] = []
    for start, end in ranges:
        node_count = end - start
        if node_count < 2:
            continue
        mask = (
            (edge_index[0] >= start)
            & (edge_index[0] < end)
            & (edge_index[1] >= start)
            & (edge_index[1] < end)
        )
        local_edges = edge_index[:, mask] - start
        requested = int(math.ceil(local_edges.size(1) * ratio))
        if requested == 0:
            continue
        random_edges = negative_sampling(
            local_edges,
            num_nodes=node_count,
            num_neg_samples=requested,
            method="sparse",
            force_undirected=True,
        )
        if random_edges.numel() > 0:
            generated.append(random_edges + start)

    if not generated:
        return edge_index.new_empty((2, 0), dtype=torch.long)
    return merge_edge_indices(generated, num_nodes=num_nodes).to(device)


def generate_global_attention_edges(
    node_type: torch.Tensor,
    num_nodes: int,
    global_node_types: Sequence[int],
    sample_ratio: float,
    batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """指定種別から選んだノードを、同じグラフの全ノードに双方向で接続する。"""
    if sample_ratio < 0.0 or sample_ratio > 1.0:
        raise ValueError("global attention sample_ratio は0以上1以下である必要があります。")
    if sample_ratio == 0.0 or not global_node_types:
        return node_type.new_empty((2, 0), dtype=torch.long)
    if node_type.numel() != num_nodes:
        raise ValueError("node_type の要素数は num_nodes と一致する必要があります。")

    device = node_type.device
    node_type = node_type.reshape(-1).to(dtype=torch.long)
    ranges = _batch_ranges(batch, num_nodes=num_nodes, device=device)
    allowed_types = torch.as_tensor(global_node_types, dtype=torch.long, device=device)
    generated: List[torch.Tensor] = []

    for start, end in ranges:
        local_types = node_type[start:end]
        candidates = torch.nonzero(
            torch.isin(local_types, allowed_types), as_tuple=False
        ).reshape(-1) + start
        if candidates.numel() == 0:
            continue

        selected_count = min(
            candidates.numel(), max(1, int(math.ceil(candidates.numel() * sample_ratio)))
        )
        selected = candidates[
            torch.randperm(candidates.numel(), device=device)[:selected_count]
        ]
        all_nodes = torch.arange(start, end, dtype=torch.long, device=device)
        sources = selected.repeat_interleave(all_nodes.numel())
        destinations = all_nodes.repeat(selected.numel())
        forward = torch.stack([sources, destinations], dim=0)
        reverse = torch.stack([destinations, sources], dim=0)
        edges = torch.cat([forward, reverse], dim=1)
        generated.append(edges[:, edges[0] != edges[1]])

    if not generated:
        return node_type.new_empty((2, 0), dtype=torch.long)
    return merge_edge_indices(generated, num_nodes=num_nodes).to(device)


def compute_k_hop_edge_index(
    edge_index: torch.Tensor,
    num_hops: int,
    num_nodes: int,
) -> torch.Tensor:
    """隣接行列の疎行列積から、最大 num_hops 歩の接続を求める。"""
    edge_index_device = edge_index.device
    
    adj = torch.sparse_coo_tensor(
        edge_index,
        values=torch.ones(
            edge_index.size(1), dtype=torch.float32, device=edge_index_device
        ),
        size=(num_nodes, num_nodes),
    ).coalesce()

    adj_k = adj.clone()
    
    for _ in range(num_hops - 1):
        # 1 歩ずつ接続を広げ、短い経路で到達した接続も保持する。
        adj_k = adj_k + torch.sparse.mm(adj_k, adj)
        adj_k = adj_k.coalesce()

        # 行列積でできた自己ループは除く。
        indices = adj_k.indices()
        mask = indices[0] != indices[1]
        
        adj_k = torch.sparse_coo_tensor(
            indices=indices[:, mask],
            values=adj_k.values()[mask],
            size=adj_k.size(),
        ).coalesce()

    khop_edge_index = adj_k.indices()
    return khop_edge_index


def compute_k_hop_graph(
    graph: Data,
    num_hops: int,
    add_edge_features_to_khop: bool = False,
    device: str = "cpu",
    world_pos_index_start: int = 0,
    world_pos_index_end: int = 3,
) -> Data:
    """接続を K-hop 以内に広げたグラフを返す。指定時はエッジ特徴量も再計算する。"""
    if num_hops == 1:
        return graph

    edge_index = graph.edge_index
    num_nodes = graph.num_nodes

    khop_edge_index = compute_k_hop_edge_index(
        edge_index=edge_index,
        num_hops=num_hops,
        num_nodes=num_nodes,
    ).to(device)

    khop_mesh_graph = graph.clone()
    khop_mesh_graph.edge_index = khop_edge_index.to(device)

    if add_edge_features_to_khop:
        transforms = [
            T.Cartesian(norm=False),
            T.Distance(norm=False),
        ]
        edge_feature_computer = T.Compose(transforms)
        khop_mesh_graph.edge_attr = None
        khop_mesh_graph = edge_feature_computer(khop_mesh_graph).to(device)

    return khop_mesh_graph


def create_subgraphs(
    graph: Data, num_partitions: int, partition_method: str = "metis"
):
    """METIS でグラフを分割し、分割ごとの元のノード番号を返す。"""
    if partition_method not in PARTITION_METHODS:
        raise ValueError(f"サポートされていない分割手法です: {partition_method}。利用可能: {PARTITION_METHODS}")
        
    if partition_method == "metis":
        topology = Data(edge_index=graph.edge_index, num_nodes=graph.num_nodes)
        cluster = ClusterData(topology, num_parts=num_partitions, log=False)
        
        partition = cluster.partition
        # METIS の並べ替え結果から、各分割のノード番号を切り出す。
        partitioned_node_ids = [
            partition.node_perm[partition.partptr[i] : partition.partptr[i + 1]].cpu()
            for i in range(num_partitions)
        ]
        return partitioned_node_ids


def meshdata_to_graph(
    points: np.ndarray,
    cells: np.ndarray,
    point_data: Optional[dict[str, np.ndarray]],
    time: Union[int, float] = 1,
    target: Optional[dict[str, np.ndarray]] = None,
    return_only_node_features: bool = False,
    id: Optional[str] = None,
    next_data: Optional[np.ndarray] = None,
) -> Data:
    """座標・セル・ノードごとの物理量を PyG グラフにまとめる。"""
    def pack_fields(fields):
        columns = [np.asarray(values) for values in fields]
        return torch.as_tensor(
            np.concatenate([values[:, None] if values.ndim == 1 else values for values in columns], axis=1),
            dtype=torch.float32,
        )

    time_column = np.full(len(points), time, dtype=np.float32)
    node_features = pack_fields([*(point_data or {}).values(), time_column])

    if return_only_node_features:
        return node_features

    target_features = pack_fields(target.values()) if target else None

    # セルを [頂点数, セル数] にそろえる。
    tetra = None
    cells = torch.as_tensor(cells, dtype=torch.long).T.contiguous()
    
    if cells.shape[0] == 4:
        tetra = cells
        # 四面体の接続を保存し、エッジ生成用に四つの三角形面も取り出す。
        face = torch.cat(
            [
                cells[0:3],
                cells[1:4],
                torch.stack([cells[2], cells[3], cells[0]], dim=0),
                torch.stack([cells[3], cells[0], cells[1]], dim=0),
            ],
            dim=1,
        )
    elif cells.shape[0] == 3:
        face = cells
    else:
        raise ValueError("セルには三角形（3頂点）または四面体（4頂点）が必要です。")

    return MeshData(
        x=node_features,
        face=face,
        tetra=tetra,
        y=target_features,
        pos=torch.tensor(points, dtype=torch.float32),
        id=id,
        next_data=next_data,
    )


def mesh_to_graph(
    mesh: Mesh,
    time: Union[int, float] = 1,
    target_mesh: Optional[Mesh] = None,
    target_fields: Optional[List[str]] = None,
) -> Data:
    """meshio のメッシュを PyG グラフに変換する。四角形は 2 枚の三角形に分ける。"""
    target = None
    if target_mesh is not None and target_fields:
        target = {field: target_mesh.point_data[field] for field in target_fields}

    cells_by_type = mesh.cells_dict
    if "tetra" in cells_by_type:
        cells = cells_by_type["tetra"]
    else:
        triangles = []
        if "triangle" in cells_by_type:
            triangles.append(cells_by_type["triangle"])
        if "quad" in cells_by_type:
            quads = cells_by_type["quad"]
            triangles.extend([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        if not triangles:
            raise ValueError("メッシュに triangle、quad、tetra のいずれかが必要です。")
        cells = np.concatenate(triangles, axis=0)

    return meshdata_to_graph(
        points=mesh.points,
        cells=cells,
        point_data=mesh.point_data,
        time=time,
        target=target,
    )


def torch_graph_to_mesh(graph: Data, node_features_mapping: dict[str, int]) -> Mesh:
    """PyG グラフを meshio のメッシュに戻し、指定したノード特徴量を点データに付ける。"""
    point_data = {
        f: graph.x[:, indx].detach().cpu().numpy()
        for f, indx in node_features_mapping.items()
    }

    tetra = getattr(graph, "tetra", None)
    cells_type = "tetra" if tetra is not None else "triangle"
    topology = tetra if tetra is not None else graph.face
    if topology is None:
        raise ValueError("メッシュ変換には face または tetra が必要です。")
    cells = topology.T.detach().cpu().numpy()

    return Mesh(
        graph.pos.detach().cpu().numpy(),
        [(cells_type, cells)],
        point_data=point_data,
    )


def get_masked_indexes(graph: Data, masking_ratio: float = 0.15) -> torch.Tensor:
    """指定したマスク率に従い、残すノードを重複なしで無作為に選ぶ。"""
    n, _ = graph.x.shape
    nodes_to_keep = 1 - masking_ratio
    num_rows_to_sample = int(nodes_to_keep * n)
    
    random_indices = torch.randperm(n)
    selected_indices = random_indices[:num_rows_to_sample]

    return selected_indices
