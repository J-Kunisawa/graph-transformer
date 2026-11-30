import enum
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss
from torch_geometric.data import Data

from graphphysics.utils.nodetype import NodeType
from graphphysics.utils.vectorial_operators import (
    compute_divergence,
    compute_gradient,
    compute_vector_gradient_product,
)

def _prepare_mask_for_loss(
    network_output: torch.Tensor,
    node_type: torch.Tensor,
    masks: list[NodeType],
    selected_indexes: torch.Tensor = None,
    component_mask: torch.Tensor = None,
):
    """指定されたノード種別、または成分マスクに従って損失の対象を選ぶ。
    selected_indexes に含まれるノードは対象から外す。
    """
    if component_mask is None:
        if not masks:
            raise ValueError("損失計算対象のNodeTypeを1つ以上指定してください。")
        node_type = node_type.reshape(-1)
        mask = torch.zeros_like(node_type, dtype=torch.bool)
        for node_type_value in masks:
            mask = torch.logical_or(mask, node_type == int(node_type_value))
    else:
        mask = component_mask

    if selected_indexes is not None:
        n, _ = network_output.shape
        selected_indexes = torch.as_tensor(
            selected_indexes, dtype=torch.long, device=node_type.device
        )
        nodes_mask = ~torch.isin(
            torch.arange(n, device=node_type.device), selected_indexes
        )
        if component_mask is not None:
            nodes_mask = nodes_mask.unsqueeze(-1)
        mask = torch.logical_and(nodes_mask, mask)

    return mask


def _safe_masked_mean(errors: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """対象が空なら、勾配のつながりを保ったゼロを返す。"""
    if errors.numel() == 0:
        return reference.sum() * 0.0
    return errors.mean()


class L2Loss(_Loss):
    """対象ノードまたは成分の平均二乗誤差（MSE）を返す。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def __name__(self):
        return "MSE"

    def forward(
        self,
        target: torch.Tensor,
        network_output: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        component_mask: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output, node_type, masks, selected_indexes, component_mask
        )
        errors = ((network_output - target) ** 2)[mask]
        return _safe_masked_mean(errors, network_output)


class ComponentL2Loss(_Loss):
    """標準化した速度 2 成分と圧力の MSE を、成分ごとの重みで合算する。"""

    component_names = ("u", "v", "p")

    def __init__(self, component_weights: dict[str, float], **kwargs):
        super().__init__(**kwargs)
        if not isinstance(component_weights, dict) or set(component_weights) != set(self.component_names):
            raise ValueError("loss.component_weights には u, v, p の重みを指定してください。")

        weights = tuple(component_weights[name] for name in self.component_names)
        if any(type(weight) not in (int, float) or weight < 0 for weight in weights):
            raise ValueError("u, v, p の重みは有限の非負数にしてください。")
        total_weight = sum(weights)
        if not math.isfinite(total_weight) or total_weight <= 0:
            raise ValueError("u, v, p の重みの合計は有限かつ正にしてください。")
        self.component_weights = tuple(weight / total_weight for weight in weights)

    def forward(
        self,
        target: torch.Tensor,
        network_output: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        return_components: bool = False,
        component_mask: torch.Tensor = None,
        **kwargs,
    ):
        if network_output.ndim != 2 or network_output.shape[1] != 3 or target.shape != network_output.shape:
            raise ValueError("成分別MSEには予測値と教師値の両方に u, v, p の3成分が必要です。")

        mask = _prepare_mask_for_loss(network_output, node_type, masks, selected_indexes, component_mask)
        error = network_output - target
        if component_mask is not None:
            squared_error = error.masked_fill(~mask, 0).square()
            component_losses = squared_error.sum(dim=0) / mask.sum(dim=0).clamp_min(1)
        else:
            squared_error = error[mask].square()
            component_losses = (
                squared_error.mean(dim=0) if squared_error.numel() else squared_error.sum(dim=0)
            )

        weights = component_losses.new_tensor(self.component_weights)
        loss = (weights * component_losses).sum()
        if return_components:
            return loss, component_losses
        return loss


class CosineLoss(_Loss):
    """対象ノードで、予測と教師値のベクトルの向きを比較する。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cos = nn.CosineEmbeddingLoss(reduction="none")

    @property
    def __name__(self):
        return "Cosine"

    def forward(
        self,
        target: torch.Tensor,
        network_output: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output, node_type, masks, selected_indexes
        )
        # CosineEmbeddingLoss のラベル 1 は、同じ向きを教師とする。
        target_tensor = torch.ones(
            target.shape[0], device=mask.device, dtype=target.dtype
        )
        errors = self.cos(network_output, target, target_tensor)[mask]
        return _safe_masked_mean(errors, network_output)


class L1SmoothLoss(_Loss):
    """小さな誤差には二乗、大きな誤差には絶対値を使う Smooth L1 損失。"""
    def __init__(self, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    @property
    def __name__(self):
        return "L1Smooth"

    def forward(
        self,
        target: torch.Tensor,
        network_output: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output, node_type, masks, selected_indexes
        )
        errors = F.smooth_l1_loss(
            network_output, target, reduction="none", beta=self.beta
        )[mask]
        return _safe_masked_mean(errors, network_output)


class GradientL2Loss(_Loss):
    """物理単位で求めた空間勾配について、予測と教師値の平均二乗誤差を返す。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def __name__(self):
        return "GradientL2Loss"

    def forward(
        self,
        graph: Data,
        target_physical: torch.Tensor,
        network_output_physical: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        target_gradient: torch.Tensor = None,
        network_output_gradient: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output_physical, node_type, masks, selected_indexes
        )

        if network_output_gradient is None:
            network_output_gradient = compute_gradient(
                graph, network_output_physical, method=gradient_method
            )
        if target_gradient is None:
            target_gradient = compute_gradient(
                graph, target_physical, method=gradient_method
            )
            
        errors = ((network_output_gradient - target_gradient) ** 2)[mask]
        return _safe_masked_mean(errors, network_output_physical)


class ConvectionL2Loss(_Loss):
    """予測と教師値から対流項 (u·∇)u を求め、平均二乗誤差を返す。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def __name__(self):
        return "ConvectionL2Loss"

    def forward(
        self,
        graph: Data,
        target_physical: torch.Tensor,
        network_output_physical: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        target_gradient: torch.Tensor = None,
        network_output_gradient: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output_physical, node_type, masks, selected_indexes
        )
        
        network_output_convection = compute_vector_gradient_product(
            graph, network_output_physical, gradient=network_output_gradient,
            method=gradient_method,
        )
        target_convection = compute_vector_gradient_product(
            graph, target_physical, gradient=target_gradient,
            method=gradient_method,
        )
        
        errors = ((network_output_convection - target_convection) ** 2)[mask]
        return _safe_masked_mean(errors, network_output_physical)


class DivergenceL2Loss(_Loss):
    """速度場の発散 ∇·u の二乗平均を返す。非圧縮性流れでは発散をゼロに近づける。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def __name__(self):
        return "DivergenceL2Loss"

    def forward(
        self,
        graph: Data,
        network_output_physical: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        network_output_gradient: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output_physical, node_type, masks, selected_indexes
        )
        divergence = compute_divergence(
            graph, network_output_physical, gradient=network_output_gradient,
            method=gradient_method,
        )
        errors = (divergence**2)[mask]
        return _safe_masked_mean(errors, network_output_physical)


class DivergenceL1Loss(_Loss):
    """速度場の発散の絶対値を平均する。"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def __name__(self):
        return "DivergenceL1Loss"

    def forward(
        self,
        graph: Data,
        network_output_physical: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        network_output_gradient: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output_physical, node_type, masks, selected_indexes
        )
        divergence = compute_divergence(
            graph, network_output_physical, gradient=network_output_gradient,
            method=gradient_method,
        )
        errors = torch.abs(divergence)[mask]
        return _safe_masked_mean(errors, network_output_physical)


class DivergenceL1SmoothLoss(_Loss):
    """速度場の発散とゼロの間の Smooth L1 損失を返す。"""
    def __init__(self, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    @property
    def __name__(self):
        return "DivergenceL1Smooth"

    def forward(
        self,
        graph: Data,
        network_output_physical: torch.Tensor,
        node_type: torch.Tensor,
        masks: list[NodeType],
        selected_indexes: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        network_output_gradient: torch.Tensor = None,
        **kwargs
    ) -> torch.Tensor:
        mask = _prepare_mask_for_loss(
            network_output_physical, node_type, masks, selected_indexes
        )
        divergence = compute_divergence(
            graph, network_output_physical, gradient=network_output_gradient,
            method=gradient_method,
        )
        zeros = torch.zeros_like(divergence)
        errors = F.smooth_l1_loss(divergence, zeros, reduction="none", beta=self.beta)[
            mask
        ]
        return _safe_masked_mean(errors, network_output_physical)


class MultiLoss(_Loss):
    """複数の損失を重み付きで合算し、必要な空間勾配を共有する。"""
    def __init__(self, losses, weights, **kwargs):
        super().__init__(**kwargs)
        if not losses or len(losses) != len(weights):
            raise ValueError("loss.type と loss.weights は同じ長さで1件以上必要です。")
        if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("loss.weights には有限の非負数を指定してください。")
        if not any(weights):
            raise ValueError("loss.weights には正の重みを1つ以上指定してください。")
        self.losses = nn.ModuleList(losses)
        self.weights = weights

    @property
    def __name__(self):
        return "MultiLoss"

    def forward(
        self,
        graph: Data = None,
        network_output_physical: torch.Tensor = None,
        target_physical: torch.Tensor = None,
        gradient_method: str = "finite_diff",
        return_all_losses: bool = False,
        **kwargs
    ) -> torch.Tensor:

        network_output_gradient = None
        target_gradient = None

        # 各損失で使う勾配を 1 回だけ計算する。発散損失だけなら教師値の勾配は不要。
        needs_target_gradient = any(isinstance(loss, (GradientL2Loss, ConvectionL2Loss)) for loss in self.losses)
        needs_prediction_gradient = needs_target_gradient or any(
            isinstance(loss, (DivergenceL2Loss, DivergenceL1Loss, DivergenceL1SmoothLoss))
            for loss in self.losses
        )
        if needs_prediction_gradient:
            network_output_gradient = compute_gradient(
                graph=graph, field=network_output_physical, method=gradient_method,
            )
        if needs_target_gradient:
            target_gradient = compute_gradient(
                graph=graph, field=target_physical, method=gradient_method,
            )

        losses = [
            w
            * loss(
                graph=graph,
                network_output_physical=network_output_physical,
                target_physical=target_physical,
                gradient_method=gradient_method,
                network_output_gradient=network_output_gradient,
                target_gradient=target_gradient,
                **kwargs
            )
            for w, loss in zip(self.weights, self.losses)
        ]
        
        errors = sum(losses)
        
        if return_all_losses:
            # 内訳は重みを掛けた値で返し、学習ログに使えるようにする。
            return errors, losses
        else:
            return errors


class LossType(enum.Enum):
    """設定ファイルの損失名と実装クラスを対応付ける。"""
    L2LOSS = L2Loss
    COSINEL2LOSS = CosineLoss
    L1SMOOTHLOSS = L1SmoothLoss
    GRADIENTL2LOSS = GradientL2Loss
    CONVECTIONL2LOSS = ConvectionL2Loss
    DIVERGENCEL2LOSS = DivergenceL2Loss
    DIVERGENCEL1LOSS = DivergenceL1Loss
    DIVERGENCEL1SMOOTHLOSS = DivergenceL1SmoothLoss
