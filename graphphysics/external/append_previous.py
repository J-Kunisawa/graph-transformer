import torch
from torch_geometric.data import Data

def build_features(graph: Data) -> Data:
    # 先頭 3 列は現在の速度 2 成分と圧力。
    current_velocity_and_p = graph.x[:, 0:3]
    
    # ノード種別や時刻など、物理量より後ろの列も保持する。
    original_node_type = graph.x[:, 3:]
    
    if getattr(graph, "previous_data", None) is not None:
        previous_data = graph.previous_data[:, 0:3].to(current_velocity_and_p.device)
    else:
        # 前フレームがなければ差分をゼロにする。
        previous_data = current_velocity_and_p.clone()
        
    # 現在値から前フレームの値を引く。時間刻み幅による除算は行わない。
    diff = current_velocity_and_p - previous_data
    
    # 出力の列順は、現在値、差分、元の残りの列。
    graph.x = torch.cat([current_velocity_and_p, diff, original_node_type], dim=1)
    
    return graph
