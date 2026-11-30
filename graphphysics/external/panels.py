import torch
from torch_geometric.data import Data

device = "cuda" if torch.cuda.is_available() else "cpu"


def build_features(graph: Data) -> Data:
    # 平面速度、圧力、レベルセット値、座標、ノード種別を入力に使う。
    current_velocity = graph.x[:, 0:2]
    pressure = graph.x[:, 3].unsqueeze(1)
    levelset = graph.x[:, 4].unsqueeze(1)
    nodetype = graph.x[:, 5].unsqueeze(1)

    graph.x = torch.cat(
        (
            current_velocity,
            pressure,
            levelset,
            graph.pos,
            nodetype,
        ),
        dim=1,
    )

    # 教師値には平面内の速度 2 成分を残す。
    graph.y = graph.y[:, 0:2]

    return graph
