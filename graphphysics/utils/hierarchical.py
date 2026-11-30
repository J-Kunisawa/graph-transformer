import json
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from torch_geometric.data import Data

from graphphysics.utils.torch_graph import meshdata_to_graph


def read_h5_metadata(
    dataset_path: str, meta_path: str
) -> Tuple[List[str], int, Dict[str, Any]]:
    """HDF5 の軌跡キー一覧、軌跡数、JSON メタデータを返す。ファイルは関数内で閉じる。"""
    with h5py.File(dataset_path, "r") as file_handle:
        datasets_index = list(file_handle.keys())

    with open(meta_path, "r") as fp:
        meta = json.load(fp)

    return datasets_index, len(datasets_index), meta


def get_h5_dataset(
    dataset_path: str, meta_path: str
) -> Tuple[h5py.File, List[str], int, Dict[str, Any]]:
    """HDF5 のハンドル、軌跡キー一覧、軌跡数、メタデータを返す。ハンドルは呼び出し側で閉じる。"""
    file_handle = h5py.File(dataset_path, "r")
    datasets_index = list(file_handle.keys())
    with open(meta_path, "r") as fp:
        meta = json.load(fp)
    return file_handle, datasets_index, len(datasets_index), meta


def get_traj_as_meshes(
    file_handle: h5py.File, traj_number: str, meta: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """指定の軌跡を一括で読み込み、メタデータの型と形状にそろえる。"""
    features = file_handle[traj_number]
    meshes = {}

    for key, field in meta["features"].items():
        data = features[key][()].astype(field["dtype"])
        data = data.reshape(field["shape"])
        meshes[key] = data

    return meshes


def get_frame_as_mesh(
    traj: Dict[str, np.ndarray],
    frame: int,
    targets: list[str] = None,
    frame_target: Optional[int] = None,
) -> Tuple[
    np.ndarray, np.ndarray, Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]
]:
    """現在フレームの座標、セル、ノードごとの物理量を取り出す。
    frame_target を指定すると、教師値と次フレームの入力用データも返す。
    """
    target_point_data = None
    next_data = None

    if frame_target is not None:
        target_point_data = {key: traj[key][frame_target] for key in targets}
        
        # 予測対象に含まれないフィールドを次フレームの入力用に分ける。
        next_data = {
            key: traj[key][frame_target]
            for key in traj.keys()
            if key not in ["mesh_pos", "cells", "node_type"] and key not in targets
        }

    point_data = {
        key: traj[key][frame]
        for key in traj.keys()
        if key not in ["mesh_pos", "cells", "node_type"]
    }
    # ノード種別は、最初のフレームの値を全フレームで共用する。
    point_data["node_type"] = traj["node_type"][0]

    mesh_pos = (
        traj["mesh_pos"][frame] if traj["mesh_pos"].ndim > 1 else traj["mesh_pos"]
    )
    cells = traj["cells"][frame] if traj["cells"].ndim > 1 else traj["cells"]

    return mesh_pos, cells, point_data, target_point_data, next_data


def get_frame_as_graph(
    traj: Dict[str, np.ndarray],
    frame: int,
    meta: Dict[str, Any],
    targets: list[str] = None,
    frame_target: Optional[int] = None,
) -> Data:
    """指定フレームのメッシュと物理量を、PyG のグラフに変換する。"""
    points, cells, point_data, target, next_data = get_frame_as_mesh(
        traj, frame, targets, frame_target
    )
    
    time = frame * meta.get("dt", 1)
    
    return meshdata_to_graph(
        points=points,
        cells=cells,
        point_data=point_data,
        time=time,
        target=target,
        next_data=next_data,
    )
