from typing import List, Optional

import numpy as np
import pyvista as pv
from torch_geometric.data import Data


def convert_to_pyvista_mesh(
    graph: Data, 
    add_all_data: bool = False,
    feature_names: Optional[List[str]] = None,
) -> pv.PolyData:
    """ノード座標とエッジから描画用の PyVista メッシュを作る。
    add_all_data が有効なら graph.x の各列を頂点データに登録する。列名の指定がなければ x0、x1 などを使う。
    """
    
    if not hasattr(graph, "pos") or graph.pos is None:
        raise ValueError("グラフオブジェクトはノード位置を指定する 'pos' 属性を持つ必要があります。")

    vertices = graph.pos.cpu().numpy()
    num_coords = vertices.shape[1]
    
    # PyVista の 3 次元座標に合わせ、2 次元データには z=0 を加える。
    if num_coords < 3:
        padding = np.zeros((vertices.shape[0], 3 - num_coords), dtype=vertices.dtype)
        vertices = np.hstack([vertices, padding])
    elif num_coords > 3:
        raise ValueError(f"サポートされていない頂点次元数です: {num_coords}")

    if not hasattr(graph, "edge_index") or graph.edge_index is None:
        raise ValueError("グラフオブジェクトはエッジのトポロジーを指定する 'edge_index' 属性を持つ必要があります。")

    edges = graph.edge_index.t().cpu().numpy()
    num_edges = edges.shape[0]
    
    # VTK の線形式に合わせ、各エッジを [2, 始点, 終点] の並びにする。
    lines = np.hstack([np.full((num_edges, 1), 2, dtype=np.int64), edges]).flatten()

    mesh = pv.PolyData(vertices, lines=lines)

    if add_all_data and hasattr(graph, "x") and graph.x is not None:
        x_data = graph.x.cpu().numpy()
        for i in range(x_data.shape[1]):
            name = feature_names[i] if feature_names and i < len(feature_names) else f"x{i}"
            mesh.point_data[name] = x_data[:, i]

        # 名前付きの速度成分が 2 つ以上あれば、速度の大きさを追加する。
        vel_keys = [k for k in ["Velocity_X", "Velocity_Y", "Velocity_Z"] if k in mesh.point_data]
        if len(vel_keys) >= 2:
            mesh.point_data["Velocity_Magnitude"] = np.linalg.norm(
                np.stack([mesh.point_data[k] for k in vel_keys], axis=-1), axis=-1
            )

    return mesh
