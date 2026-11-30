import torch
from torch_geometric.data import Data


def compute_gradient_weighted_least_squares(
    graph: Data, field: torch.Tensor, device: torch.device | str | None = None
) -> torch.Tensor:
    """セル内の物理量の差から最小二乗法で勾配を求め、面積または体積で重み付けしてノードに集約する。
    出力の形状は [ノード数, 物理量の成分数, 空間次元]。
    """

    device = field.device if device is None else device
    dtype = torch.promote_types(torch.float32, torch.promote_types(graph.pos.dtype, field.dtype))
    points = graph.pos.to(device=device, dtype=dtype)
    field = field.to(device=device, dtype=dtype)

    if field.ndim == 1:
        field = field.unsqueeze(1)

    dim_x = points.shape[1]
    dim_u = field.shape[1]

    # 四面体がある場合は、三角形面ではなく体積セルを使う。
    cells = getattr(graph, "tetra", None)
    if cells is None:
        cells = graph.face
    if cells is None:
        raise ValueError("least_squares には triangle または tetra のセル接続が必要です。")
    elements = cells.T.to(device=device, dtype=torch.long)

    D = elements.shape[1] - 1  # 基準頂点に対する辺の本数
    N = points.shape[0]

    elem_points = points[elements]
    elem_field = field[elements]

    # 各セルの第 0 頂点を基準に、座標差 A と物理量の差 B を作る。
    A = elem_points[:, 1:, :] - elem_points[:, 0:1, :]
    B = elem_field[:, 1:, :] - elem_field[:, 0:1, :]

    # セルごとに A @ grad.T = B の最小二乗解を求める。
    grad_elems = torch.linalg.lstsq(A, B).solution.transpose(1, 2)

    # 重みには三角形の面積または四面体の体積を使う。
    if D == 2:
        v1 = A[:, 0, :]
        v2 = A[:, 1, :]
        if v1.shape[1] == 3:
            # 3 次元空間にある三角形の面積は、外積の長さの半分。
            cross = torch.cross(v1, v2, dim=1)  
            volume = 0.5 * torch.norm(cross, dim=1)  
        if v1.shape[1] == 2:
            # 2 次元平面の三角形の面積は、行列式の絶対値の半分。
            cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
            volume = 0.5 * torch.abs(cross)
            
    elif D == 3:
        # 四面体の体積は行列式の絶対値の 1/6。
        volume = torch.abs(torch.linalg.det(A)) / 6.0  
    else:
        raise ValueError(f"サポートされていない要素次元数です: D={D}")

    # セルの各頂点に、重み付き勾配とセルの重みを加算する。
    gradients = field.new_zeros((N, dim_u, dim_x))
    weights = field.new_zeros((N, 1))

    for i in range(D + 1):
        idx = elements[:, i]
        gradients.index_add_(0, idx, grad_elems * volume[:, None, None])
        weights.index_add_(0, idx, volume[:, None])

    # 重みの合計で割り、ノードごとの勾配にする。分母には下限を設ける。
    gradients /= weights.clamp(min=1e-12).view(-1, 1, 1)

    return gradients


def compute_gradient_finite_differences(
    graph: Data, field: torch.Tensor, device: torch.device | str | None = None
) -> torch.Tensor:
    """エッジ方向の有限差分を、距離の二乗の逆数で重み付けしてノードに集約する。"""
    device = field.device if device is None else device
    dtype = torch.promote_types(torch.float32, torch.promote_types(graph.pos.dtype, field.dtype))
    pos = graph.pos.to(device=device, dtype=dtype)
    edges = graph.edge_index.to(device)
    
    # 双方向のエッジを 1 本にまとめ、同じノード対の重複を除く。
    edges = torch.unique(torch.sort(edges.T, dim=1)[0], dim=0).T
    field = field.to(device=device, dtype=dtype)
    if field.ndim == 1:
        field = field.unsqueeze(-1)

    N, D = pos.shape
    _, F = field.shape
    i, j = edges[0], edges[1]

    eps = 1e-8

    dx = pos[j] - pos[i]
    du = field[j] - field[i]
    distances = torch.norm(dx, dim=1)

    # エッジの勾配寄与を、外積 (du ⊗ dx) / ||dx||² で求める。
    gradient_edges = du.unsqueeze(2) * dx.unsqueeze(1) / (
        distances.view(-1, 1, 1) ** 2 + eps
    )

    # 近いノード対の寄与を大きくする。
    weight_edges = 1.0 / (distances**2 + eps)
    weight_sums = field.new_zeros(N)
    
    weight_sums.index_add_(0, i, weight_edges)
    weight_sums.index_add_(0, j, weight_edges)

    # エッジの寄与を両端のノードに加算する。
    gradient_edges = gradient_edges * weight_edges.view(-1, 1, 1)
    gradient = field.new_zeros((N, F, D))
    gradient.index_add_(0, i, gradient_edges)
    gradient.index_add_(0, j, gradient_edges)

    gradient = gradient / (weight_sums[:, None, None] + eps)
    return gradient


def compute_gradient(
    graph: Data,
    field: torch.Tensor,
    method: str = "least_squares",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """指定された最小二乗法または有限差分法で空間勾配を求める。"""
    if method == "least_squares":
        return compute_gradient_weighted_least_squares(graph, field, device=device)
    elif method == "finite_diff":
        return compute_gradient_finite_differences(graph, field, device=device)
    else:
        raise ValueError(f"未知の勾配計算手法が指定されました: {method}")


def compute_vector_gradient_product(
    graph: Data,
    field: torch.Tensor,
    gradient: torch.Tensor = None,
    method: str = "finite_diff",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """速度と空間勾配の空間軸で内積を取り、対流項 (u·∇)u を求める。"""
    device = field.device if device is None else device
    if gradient is None:
        gradient = compute_gradient(
            graph, field, method=method, device=device
        )
    gradient = gradient.to(device)
    # 速度は先頭列から読み取る。平面流れで欠けている軸の速度はゼロとみなす。
    axes = min(field.shape[-1], gradient.shape[-1])
    velocity = field[:, :axes].to(gradient)
    return (velocity[:, None, :] * gradient[..., :axes]).sum(dim=-1)


def compute_divergence(
    graph: Data,
    field: torch.Tensor,
    gradient: torch.Tensor = None,
    method: str = "finite_diff",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """速度の各成分を対応する空間軸で微分し、その和である発散を返す。"""
    if gradient is None:
        gradient = compute_gradient(
            graph, field, method=method, device=device
        )

    # 勾配の対角成分 ∂u/∂x、∂v/∂y、∂w/∂z を足す。
    gradient = gradient.to(field.device if device is None else device)
    divergence = gradient.diagonal(dim1=1, dim2=2).sum(dim=-1)
    return divergence
