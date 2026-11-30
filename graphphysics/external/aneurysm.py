import torch
from torch_geometric.data import Data

from graphphysics.utils.nodetype import NodeType


def aneurysm_node_type(graph: Data) -> torch.Tensor:
    device = graph.x.device
    v_x = graph.x[:, 0]
    wall_inputs = graph.x[:, 3]
    node_type = torch.zeros(v_x.shape, device=device)

    wall_mask = wall_inputs == 1.0

    inflow_mask = torch.logical_and(graph.pos[:, 1] == 0.0, graph.pos[:, 0] <= 0)

    outflow_mask = torch.logical_and(graph.pos[:, 1] == 0.0, graph.pos[:, 0] >= 0)

    node_type[wall_mask] = NodeType.WALL_BOUNDARY
    node_type[inflow_mask] = NodeType.INFLOW
    node_type[outflow_mask] = NodeType.OUTFLOW

    return node_type


def build_features(graph: Data) -> Data:
    node_type = aneurysm_node_type(graph)

    current_velocity = graph.x[:, 0:3]

    if getattr(graph, "previous_data", None) is not None:
        if isinstance(graph.previous_data, dict):
            previous_velocity = torch.as_tensor(graph.previous_data["Vitesse"]).to(current_velocity)[:, :3]
        else:
            previous_velocity = graph.previous_data[:, 0:3]
    else:
        previous_velocity = current_velocity

    acceleration = current_velocity - previous_velocity
    # 観測済みの流入速度の差分を要約し、入力特徴量に加える。
    inflow_acceleration = acceleration[node_type == NodeType.INFLOW]
    inflow_stats = acceleration.new_zeros(3)
    if inflow_acceleration.numel():
        inflow_stats = torch.stack([
            inflow_acceleration.mean(), inflow_acceleration.min(), inflow_acceleration.max(),
        ])

    graph.x = torch.cat(
        (
            graph.x,
            acceleration,
            graph.pos,
            inflow_stats.expand(graph.num_nodes, -1),
            node_type.unsqueeze(1),
        ),
        dim=1,
    )

    return graph
