import copy
import os
import shutil
from typing import List

import h5py
import meshio
import numpy as np
from lxml import etree
from torch_geometric.data import Data


def convert_to_meshio_vtu(graph: Data, add_all_data: bool = False) -> meshio.Mesh:
    """PyG グラフを meshio メッシュに変換し、速度・圧力の予測値と教師値を登録する。
    速度は先頭 2 列から作り、3 列目があれば圧力に使う。両値があれば予測値から教師値を引いた誤差も登録する。
    add_all_data が有効なら、入力と教師値の全列を x0、y0 などの名前で付ける。
    """

    if not hasattr(graph, "pos") or graph.pos is None:
        raise ValueError("グラフはノード座標を持つ 'pos' 属性を含んでいる必要があります。")

    vertices = graph.pos.cpu().numpy()
    num_coords = vertices.shape[1]
    if num_coords < 3:
        # 2 次元座標は z=0 を補って 3 次元にする。
        padding = np.zeros((vertices.shape[0], 3 - num_coords), dtype=vertices.dtype)
        vertices = np.hstack([vertices, padding])
    elif num_coords > 3:
        raise ValueError(f"サポートされていない頂点次元数です: {num_coords}")

    if not hasattr(graph, "face") or graph.face is None:
        raise ValueError("グラフは面の接続インデックスを持つ 'face' 属性を含んでいる必要があります。")

    # 四面体があれば体積セルを優先し、なければ三角形を使う。
    faces = (
        (graph.tetra if getattr(graph, "tetra", None) is not None else graph.face)
        .cpu()
        .numpy()
        .T
    )
    cells = [
        ("tetra" if getattr(graph, "tetra", None) is not None else "triangle", faces)
    ]

    mesh = meshio.Mesh(vertices, cells)
    num_nodes = vertices.shape[0]

    if hasattr(graph, "x") and graph.x is not None and graph.x.shape[1] >= 2:
        x_data_np = graph.x.cpu().numpy()
        
        # 平面速度を 3 成分の配列で保存し、z 成分はゼロにする。
        U_pred_3d = np.zeros((num_nodes, 3), dtype=np.float32)
        U_pred_3d[:, 0] = x_data_np[:, 0]
        U_pred_3d[:, 1] = x_data_np[:, 1]
        mesh.point_data["U_pred"] = U_pred_3d

        if x_data_np.shape[1] >= 3:
            mesh.point_data["p_pred"] = x_data_np[:, 2].astype(np.float32)

    if hasattr(graph, "y") and graph.y is not None and graph.y.shape[1] >= 2:
        y_data_np = graph.y.cpu().numpy()
        
        U_target_3d = np.zeros((num_nodes, 3), dtype=np.float32)
        U_target_3d[:, 0] = y_data_np[:, 0]
        U_target_3d[:, 1] = y_data_np[:, 1]
        mesh.point_data["U_target"] = U_target_3d

        if y_data_np.shape[1] >= 3:
            mesh.point_data["p_target"] = y_data_np[:, 2].astype(np.float32)

    # 誤差は予測値から教師値を引いた値で、単位は元の物理量と同じ。
    for field in ("U", "p"):
        pred_key = f"{field}_pred"
        target_key = f"{field}_target"
        if pred_key in mesh.point_data and target_key in mesh.point_data:
            mesh.point_data[f"{field}_error"] = (
                mesh.point_data[pred_key] - mesh.point_data[target_key]
            )

    if add_all_data and hasattr(graph, "x") and graph.x is not None:
        x_data = graph.x.cpu().numpy()
        for i in range(x_data.shape[1]):
            mesh.point_data[f"x{i}"] = x_data[:, i]

    if add_all_data and hasattr(graph, "y") and graph.y is not None:
        y_data = graph.y.cpu().numpy()
        for i in range(y_data.shape[1]):
            mesh.point_data[f"y{i}"] = y_data[:, i]

    return mesh

def vtu_to_xdmf(
    filename: str, files_list: List[str], timestep=1, remove_vtus: bool = True
) -> None:
    """共通メッシュを持つ VTU ファイルを時系列 XDMF/HDF5 にまとめる。
    remove_vtus が有効なら、変換後に元の VTU ファイルを削除する。
    """
    h5_filename = f"{filename}.h5"
    xdmf_filename = f"{filename}.xdmf"

    init_vtu = meshio.read(files_list[0])
    points = init_vtu.points
    cells = init_vtu.cells

    with meshio.xdmf.TimeSeriesWriter(xdmf_filename) as writer:
        # 座標とセル接続は先頭のメッシュから一度だけ書き出す。
        writer.write_points_cells(points, cells)

        t = 0
        for file in files_list:
            mesh = meshio.read(file)
            point_data = mesh.point_data
            cell_data = mesh.cell_data
            writer.write_data(t, point_data=point_data, cell_data=cell_data)
            t += timestep

    # meshio が作業ディレクトリに作る HDF5 を、XDMF と同じ場所に移す。
    shutil.move(
        src=os.path.join(os.getcwd(), os.path.split(h5_filename)[1]), dst=h5_filename
    )

    if remove_vtus:
        for file in files_list:
            os.remove(file)


class _CompressedTimeSeriesWriter(meshio.xdmf.TimeSeriesWriter):
    def numpy_to_xml_string(self, data):
        name = f"data{self.data_counter}"
        self.data_counter += 1
        self.h5_file.create_dataset(name, data=data, compression="gzip", compression_opts=4)
        return f"{os.path.basename(self.h5_filename)}:/{name}"


def meshes_to_xdmf(
    filename: str,
    meshes: List[meshio.Mesh],
    timestep=1,
    compress: bool = False,
) -> None:
    """メモリ上のメッシュを時系列 XDMF/HDF5 として新規保存する。
    座標とセル接続は先頭フレームから取り、compress が有効なら HDF5 を gzip 圧縮する。
    """
    h5_filename = f"{filename}.h5"
    xdmf_filename = f"{filename}.xdmf"

    points = meshes[0].points
    cells = meshes[0].cells

    writer_class = _CompressedTimeSeriesWriter if compress else meshio.xdmf.TimeSeriesWriter
    with writer_class(xdmf_filename) as writer:
        writer.write_points_cells(points, cells)

        t = 0
        for mesh in meshes:
            point_data = mesh.point_data
            cell_data = mesh.cell_data
            writer.write_data(t, point_data=point_data, cell_data=cell_data)
            t += timestep

    shutil.move(
        src=os.path.join(os.getcwd(), os.path.split(h5_filename)[1]), dst=h5_filename
    )


def append_mesh_to_xdmf(
    filename: str, mesh: meshio.Mesh, timestep: float = 1.0, compress=False
) -> None:
    """既存の時系列 XDMF/HDF5 に 1 フレームを追加する。過去の物理量は読み直さない。"""
    h5_filename = f"{filename}.h5"
    xdmf_filename = f"{filename}.xdmf"

    if not os.path.exists(h5_filename) or not os.path.exists(xdmf_filename):
        raise FileNotFoundError(f"追記対象の XDMF/HDF5 ファイルが見つかりません: {filename}")

    tree = etree.parse(xdmf_filename)
    root = tree.getroot()
    temporal_grid = root.find(
        ".//{*}Grid[@GridType='Collection'][@CollectionType='Temporal']"
    )
    if temporal_grid is None:
        raise ValueError("XDMFファイル内から時系列グリッドコレクション（Temporal Grid）を検出できませんでした。")

    time_grids = temporal_grid.findall("Grid")

    # 前フレームの時刻に時間刻み幅を加え、追記時刻を決める。
    last_grid = time_grids[-1]
    last_time = float(last_grid.find("Time").get("Value"))
    new_time = last_time + timestep

    with h5py.File(h5_filename, "a") as h5:
        existing_h5_keys = h5.keys()
        # 既存の最大連番を調べ、追記するデータセットのキーの衝突を避ける。
        last_h5_key_idx = max(int(k.replace("data", "")) for k in existing_h5_keys) if existing_h5_keys else 0
        h5_new_keys_mapping = {}
        
        for i, (field_name, field_values) in enumerate(mesh.point_data.items()):
            new_key = f"data{last_h5_key_idx + (i+1)}"
            
            if compress:
                h5.create_dataset(
                    new_key,
                    data=np.asarray(field_values),
                    chunks=True,
                    compression="gzip",
                    compression_opts=4,
                )
            else:
                h5.create_dataset(new_key, data=np.asarray(field_values))
                
            h5_new_keys_mapping[field_name] = new_key

    # 直前のフレームをひな形にし、時刻と HDF5 の参照先を更新する。
    new_grid = copy.deepcopy(last_grid)
    new_grid.find("Time").set("Value", str(new_time))

    attributes_to_remove = []
    for attribute in new_grid.iter("Attribute"):
        attr_name = attribute.attrib.get("Name")
        if attr_name in h5_new_keys_mapping:
            next_h5_key = h5_new_keys_mapping[attr_name]
            for data_item in attribute.iter("DataItem"):
                data_item.text = f"{os.path.basename(h5_filename)}:/{next_h5_key}"
        else:
            attributes_to_remove.append(attribute)

    for attribute in attributes_to_remove:
        parent = attribute.getparent()
        if parent is not None:
            parent.remove(attribute)

    temporal_grid.append(new_grid)
    
    tree.write(
        xdmf_filename, pretty_print=False, xml_declaration=False, encoding="UTF-8"
    )
