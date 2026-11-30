import json
import os
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from loguru import logger
from torch_geometric.data import Data

from graphphysics.dataset.dataset import MultiStepDataset
from graphphysics.dataset.h5_dataset import H5Dataset
from graphphysics.dataset.preprocessing import build_preprocessing
from graphphysics.dataset.xdmf_dataset import XDMFDataset
from graphphysics.models.layers import (
    set_memory_optimized_training,
    set_use_silu_activation,
)
from graphphysics.models.processors import (
    EagleProcessor,
    EncodeProcessDecode,
    EncodeTransformDecode,
    TransolverProcessor,
)
from graphphysics.models.simulator import Simulator
from graphphysics.utils.loss import ComponentL2Loss, LossType, MultiLoss
from graphphysics.utils.nodetype import NodeType


def get_preprocessing(
    param: Dict[str, Any],
    device: torch.device,
    use_edge_feature: bool = True,
    remove_noise: bool = False,
    extra_node_features: Optional[
        Union[Callable[[Data], Data], List[Callable[[Data], Data]]]
    ] = None,
    extra_edge_features: Optional[
        Union[Callable[[Data], Data], List[Callable[[Data], Data]]]
    ] = None,
):
    """設定から、ノイズ付加やワールド座標処理を含むグラフ前処理を組み立てる。"""
    preprocessing_params = param.get("transformations", {}).get("preprocessing", {})
    noise_scale = preprocessing_params.get("noise", 0)
    noise_parameters = None

    if noise_scale != 0 and not remove_noise:
        noise_parameters = {
            "noise_index_start": preprocessing_params.get("noise_index_start"),
            "noise_index_end": preprocessing_params.get("noise_index_end"),
            "noise_scale": noise_scale,
            "node_type_index": param["index"]["node_type_index"],  # ノイズから境界ノードを除くための種別列
        }

    world_pos_params = param.get("transformations", {}).get("world_pos_parameters", {})
    world_pos_parameters = None
    if world_pos_params.get("use", False):
        world_pos_parameters = {
            "world_pos_index_start": world_pos_params.get("world_pos_index_start"),
            "world_pos_index_end": world_pos_params.get("world_pos_index_end"),
            "node_type_index": param["index"]["node_type_index"],
            "radius": world_pos_params.get("radius", 0.03),
            "source": world_pos_params.get("source", "features"),
        }

    return build_preprocessing(
        noise_parameters=noise_parameters,
        world_pos_parameters=world_pos_parameters,
        add_edges_features=use_edge_feature,
        extra_node_features=extra_node_features,
        extra_edge_features=extra_edge_features,
    )


def get_model(param: Dict[str, Any], only_processor: bool = False):
    """設定されたモデルを作り、活性化関数と省メモリ設定を反映する。"""
    model_type = param.get("model", {}).get("type", "")
    
    # 物理特徴量にワンホット表現のノード種別を追加する。
    node_input_size = param["model"]["node_input_size"] + NodeType.SIZE
    
    use_silu = param.get("model", {}).get("use_silu_activation", False)
    training_params = param.get("training", {})
    enable_vram_optimizations = training_params.get("enable_vram_optimizations", False)
    use_rope = param.get("model", {}).get("use_rope_embeddings", False)
    use_gated_attention = param.get("model", {}).get("use_gated_attention", False)
    use_gated_mlp = param.get("model", {}).get("use_gated_mlp", False)
    use_temporal_block = training_params.get("use_temporal_block", False)
    rope_pos_dimension = param.get("model", {}).get("rope_pos_dimension", 3)
    rope_base = param.get("model", {}).get("rope_base", 10000.0)
    rope_length_scale = 1.0
    if use_rope:
        meta_path = param.get("dataset", {}).get("meta_path")
        if meta_path is None:
            raise ValueError(
                "RoPEの無次元化に必要な dataset.meta_path が設定されていません。"
            )
        with open(meta_path, "r") as fp:
            dataset_meta = json.load(fp)
        rope_length_scale = dataset_meta.get("geometry", {}).get(
            "obstacle_diameter"
        )
        if rope_length_scale is None:
            raise ValueError(
                "use_rope_embeddings=True の場合、meta.json に "
                "geometry.obstacle_diameter を設定してください。"
            )
        rope_length_scale = float(rope_length_scale)
        if rope_length_scale <= 0:
            raise ValueError(
                "geometry.obstacle_diameter は正の値である必要があります。"
            )
    dropout = param.get("model", {}).get(
        "dropout", param.get("model", {}).get("dropout_rate", 0.0)
    )
    mlp_ratio = param.get("model", {}).get("mlp_ratio", 1)
    slice_num = param.get("model", {}).get("slice_num", 32)
    ref = param.get("model", {}).get("ref", 8)
    unified_pos = param.get("model", {}).get("unified_pos", False)
    adjacency_augmentation = param.get("model", {}).get(
        "adjacency_augmentation", param.get("adjacency_augmentation", {})
    )
    
    # レイヤーの構築前に、共通の活性化関数と省メモリ設定を切り替える。
    set_use_silu_activation(use_silu)
    set_memory_optimized_training(enable_vram_optimizations)

    if model_type == "epd":
        return EncodeProcessDecode(
            message_passing_num=param["model"]["message_passing_num"],
            node_input_size=node_input_size,
            edge_input_size=param["model"]["edge_input_size"],
            output_size=param["model"]["output_size"],
            hidden_size=param["model"]["hidden_size"],
            only_processor=only_processor,
            use_rope_embeddings=use_rope,
            use_gated_attention=use_gated_attention,
            use_gated_mlp=use_gated_mlp,
            rope_pos_dimension=rope_pos_dimension,
            rope_base=rope_base,
            use_temporal_block=use_temporal_block,
        )
    elif model_type == "transformer":
        return EncodeTransformDecode(
            message_passing_num=param["model"]["message_passing_num"],
            node_input_size=node_input_size,
            output_size=param["model"]["output_size"],
            hidden_size=param["model"]["hidden_size"],
            num_heads=param["model"]["num_heads"],
            only_processor=only_processor,
            use_rope_embeddings=use_rope,
            use_gated_attention=use_gated_attention,
            rope_pos_dimension=rope_pos_dimension,
            rope_base=rope_base,
            rope_length_scale=rope_length_scale,
            use_temporal_block=use_temporal_block,
            adjacency_augmentation=adjacency_augmentation,
        )
    elif model_type == "transolver":
        return TransolverProcessor(
            message_passing_num=param["model"]["message_passing_num"],
            node_input_size=node_input_size,
            output_size=param["model"]["output_size"],
            hidden_size=param["model"]["hidden_size"],
            num_heads=param["model"]["num_heads"],
            dropout=dropout,
            mlp_ratio=mlp_ratio,
            slice_num=slice_num,
            ref=ref,
            unified_pos=unified_pos,
            use_rope_embeddings=use_rope,
            use_gated_attention=use_gated_attention,
            rope_pos_dimension=rope_pos_dimension,
            rope_base=rope_base,
            use_temporal_block=use_temporal_block,
        )
    elif model_type == "eagle":
        model_params = param["model"]
        return EagleProcessor(
            message_passing_num=model_params["message_passing_num"],
            node_input_size=node_input_size,
            output_size=model_params["output_size"],
            hidden_size=model_params.get("hidden_size", 128),
            num_heads=model_params.get("num_heads", 4),
            dropout=dropout,
            token_size=model_params.get("token_size"),
            cluster_size=model_params.get("cluster_size", 20),
            space_dim=model_params.get("space_dim", 2),
            eagle_gnn_layers=model_params.get("eagle_gnn_layers", 4),
            pos_frequencies=model_params.get("pos_frequencies", 8),
            pos_frequency_start=model_params.get("pos_frequency_start", -3),
        )
    else:
        raise ValueError(f"モデルタイプ '{model_type}' はサポートされていません。")


def get_simulator(param: Dict[str, Any], model, device: torch.device) -> Simulator:
    """モデルを、入出力の標準化と予測方式を管理する Simulator で包む。"""
    node_input_size = param["model"]["node_input_size"] + NodeType.SIZE

    return Simulator(
        node_input_size=node_input_size,
        edge_input_size=param["model"]["edge_input_size"],
        output_size=param["model"]["output_size"],
        feature_index_start=param["index"]["feature_index_start"],
        feature_index_end=param["index"]["feature_index_end"],
        output_index_start=param["index"]["output_index_start"],
        output_index_end=param["index"]["output_index_end"],
        node_type_index=param["index"]["node_type_index"],
        model=model,
        device=device,
        direct_output_indices=param["model"].get("direct_output_indices", ()),
    )


def get_dataset(
    param: Dict[str, Any],
    preprocessing: Callable[[Data], Data],
    masking_ratio: Optional[float] = None,
    use_edge_feature: bool = True,
    use_previous_data: bool = False,
    switch_to_val: bool = False,
    use_test: bool = False,
    use_partitioning: bool = False,
    num_partitions: int = None,
    max_nodes_per_partition: int = None,
    multi_step_steps: int = 1,
):
    """指定したデータ分割と形式に対応するデータセットを作る。"""
    dataset_params = param.get("dataset", {})
    targets = dataset_params.get("targets", [])
    if len(targets) == 0:
        raise ValueError("モデルが予測すべきターゲット属性リスト（targets）を1つ以上指定してください。")
        
    khop = dataset_params.get("khop", 1)
    new_edges_ratio = dataset_params.get("new_edges_ratio", 0)
    extension = dataset_params.get("extension", "")
    legacy_train_key = {"h5": "h5_path", "xdmf": "xdmf_folder"}.get(extension)
    if legacy_train_key is None:
        raise ValueError(f"データセットの拡張子形式 '{extension}' はサポートされていません。")
    train_path = dataset_params.get("train_path") or dataset_params.get(legacy_train_key)
    val_path = dataset_params.get("val_path") or dataset_params.get("valid_path")
    test_path = dataset_params.get("test_path")
    if train_path:
        for key, path in (("val_path", val_path), ("test_path", test_path)):
            if path and os.path.realpath(path) == os.path.realpath(train_path):
                raise ValueError(f"dataset.{key} と訓練用のパスには別のデータを指定してください。")

    # データ分割の優先順はテスト、検証、学習。
    if use_test:
        dataset_path = test_path
        path_key = "test_path"
        meta_key = "test_meta_path"
    elif switch_to_val:
        dataset_path = val_path
        path_key = "val_path"
        meta_key = "val_meta_path"
    else:
        dataset_path = train_path
        path_key = "train_path"
        meta_key = "train_meta_path"
    if not dataset_path:
        raise ValueError(f"選択したデータ分割に dataset.{path_key} を指定してください。")

    # 分割専用のメタデータがなければ共通のメタデータを使う。
    meta_path = dataset_params.get(meta_key) or dataset_params.get("meta_path")
    if not meta_path:
        raise ValueError(f"dataset.{meta_key} または dataset.meta_path を指定してください。")

    # K-hop の処理で必要に応じてワールド座標の列範囲を渡す。
    world_pos_parameters = None
    if khop > 1:
        transformations = param.get("transformations", {})
        if "world_pos_parameters" in transformations:
            wpp = transformations["world_pos_parameters"]
            if wpp.get("use", False):
                world_pos_parameters = wpp

    if extension == "h5":
        dataset = H5Dataset(
            h5_path=dataset_path, meta_path=meta_path, targets=targets,
            preprocessing=preprocessing, masking_ratio=masking_ratio, khop=khop,
            new_edges_ratio=new_edges_ratio, add_edge_features=use_edge_feature,
            use_previous_data=use_previous_data, world_pos_parameters=world_pos_parameters,
            use_partitioning=use_partitioning, num_partitions=num_partitions,
            max_nodes_per_partition=max_nodes_per_partition,
        )
    else:
        dataset = XDMFDataset(
            xdmf_folder=dataset_path, meta_path=meta_path, targets=targets,
            preprocessing=preprocessing, masking_ratio=masking_ratio, khop=khop,
            new_edges_ratio=new_edges_ratio, add_edge_features=use_edge_feature,
            use_previous_data=use_previous_data, use_partitioning=use_partitioning,
            num_partitions=num_partitions, max_nodes_per_partition=max_nodes_per_partition,
        )

    if multi_step_steps > 1:
        return MultiStepDataset(dataset, steps=multi_step_steps)
    return dataset

def get_history_options(param, enabled=None, start=None, end=None):
    index = param["index"]
    start = index.get("previous_data_start") if start is None else start
    end = index.get("previous_data_end") if end is None else end
    if enabled is None:
        enabled = param["model"].get("use_previous_data", False)
    if enabled and (start is None or end is None or start < 0 or end - start != param["model"]["output_size"]):
        raise ValueError("履歴を使用する場合、出力と同じ幅の previous_data_start/end を指定してください。")
    if enabled and start < index["output_index_end"] and end > index["output_index_start"]:
        raise ValueError("履歴の列範囲と現在値の出力列範囲は重複できません。")
    return enabled, start, end


def get_num_workers(param: Dict[str, Any], default_num_workers: int) -> int:
    """対応するデータ形式なら、指定されたワーカー数を返す。"""
    dataset_params = param.get("dataset", {})
    extension = dataset_params.get("extension", "")
    if extension in {"h5", "xdmf"}:
        return default_num_workers
    else:
        raise ValueError(f"データセットの拡張子形式 '{extension}' はサポートされていません。")


def get_loss(param: Dict[str, Any], **kwargs):
    """設定から損失を作る。複数の損失を指定した場合は重み付きで合算する。"""
    try:
        loss_params = param["loss"]
    except KeyError:
        logger.info("損失関数（loss）の指定が無いため、デフォルトの L2Loss（MSE）へフォールバックします。")
        return LossType.L2LOSS.value(**kwargs), LossType.L2LOSS.name

    names = loss_params.get("type")
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("loss.type には損失名の空でないリストを指定してください。")
    loss_types = [LossType[name.upper()] for name in names]
    weights = loss_params.get("weights")
    if (weights is not None or len(loss_types) > 1) and (
        not isinstance(weights, list) or len(weights) != len(loss_types)
    ):
        raise ValueError("loss.type と loss.weights は同じ長さで指定してください。")
    use_component_weights = "component_weights" in loss_params
    if use_component_weights and LossType.L2LOSS not in loss_types:
        raise ValueError("loss.component_weights を使うには loss.type に l2loss が必要です。")

    losses = [
        ComponentL2Loss(loss_params["component_weights"], **kwargs)
        if loss_type is LossType.L2LOSS and use_component_weights
        else loss_type.value(**kwargs)
        for loss_type in loss_types
    ]
    loss_names = [loss_type.name for loss_type in loss_types]
    if len(losses) > 1:
        return MultiLoss(losses, weights), loss_names
    return losses[0], loss_names[0]


def get_gradient_method(param: Dict[str, Any], **kwargs) -> str:
    """物理損失に使う勾配の計算方法を返す。既定は有限差分法。"""
    gradient_method = param.get("loss", {}).get("gradient_method") or "finite_diff"
    if gradient_method not in {"finite_diff", "least_squares"}:
        raise ValueError(f"未知の勾配計算手法です: {gradient_method}")
    return gradient_method
