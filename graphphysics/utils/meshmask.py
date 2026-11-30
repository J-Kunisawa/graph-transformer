import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils.num_nodes import maybe_num_nodes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def filter_edges(
    edge_index: torch.Tensor, node_index: torch.Tensor, edge_attr: torch.Tensor = None
):
    """指定ノード同士を結ぶエッジを残し、ノード番号を振り直す。
    新しい接続、対応するエッジ特徴量、元のエッジに対するマスクを返す。
    """
    num_nodes = maybe_num_nodes(edge_index, None)
    node_index = node_index.to(device)
    
    cluster_index = torch.arange(node_index.size(0), device=node_index.device)

    # 元のノード番号から新しい番号への対応を作る。除外するノードには -1 を設定する。
    mask = node_index.new_full((num_nodes,), -1).to(device)
    mask[node_index] = cluster_index

    senders, receivers = edge_index[0], edge_index[1]
    
    senders, receivers = mask[senders], mask[receivers]
    
    mask = (senders >= 0) & (receivers >= 0)
    
    senders, receivers = senders[mask], receivers[mask]

    if edge_attr is not None:
        edge_attr = edge_attr[mask]

    return torch.stack([senders, receivers], dim=0), edge_attr, mask


def build_masked_graph(
    masked_graph: Data,
    selected_indexes: torch.Tensor,
):
    """指定ノードを残し、入力グラフの特徴量・座標・接続をその場で更新する。"""
    masked_e_index, masked_e_attr, edges_mask = filter_edges(
        masked_graph.edge_index, selected_indexes, masked_graph.edge_attr
    )

    masked_graph.edge_index = masked_e_index
    masked_graph.x = masked_graph.x[selected_indexes]
    
    if masked_graph.pos is not None:
        masked_graph.pos = masked_graph.pos[selected_indexes]

    if masked_e_attr is not None:
        masked_graph.edge_attr = masked_e_attr

    return masked_graph, edges_mask


def reconstruct_graph(
    graph: Data,
    latent_masked_graph: Data,
    selected_indexes: torch.Tensor,
    node_mask_token: torch.nn.Parameter,
    edges_mask: torch.Tensor,
    edge_encoder: nn.Module = None,
    edge_mask_token: torch.nn.Parameter = None,
) -> Data:
    """部分グラフの特徴量を元の位置に戻し、隠したノードを学習可能なマスクトークンで埋める。"""
    n, f = graph.x.shape
    
    features = torch.zeros(n, f).to(device)
    features += node_mask_token.expand(n, -1)
    
    features[selected_indexes] = latent_masked_graph.x

    latent_graph = graph.clone()
    latent_graph.x = features

    # エッジも復元する。隠したエッジには、符号化した元の特徴量にマスクトークンを加える。
    if graph.edge_attr is not None:
        n_edges, _ = graph.edge_attr.shape
        latent_graph.edge_attr = edge_encoder(latent_graph.edge_attr)
        latent_graph.edge_attr += edge_mask_token.expand(n_edges, -1)
        latent_graph.edge_attr[edges_mask] = latent_masked_graph.edge_attr

    return latent_graph
