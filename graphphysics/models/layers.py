import math
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import MessagePassing

try:
    import dgl.sparse as dglsp
    from dgl.sparse import SparseMatrix

    HAS_DGL_SPARSE = True
except (ImportError, OSError):
    HAS_DGL_SPARSE = False
    dglsp = None
    SparseMatrix = Any  # DGL がない環境でも型注釈を解決できるようにする。


_MEMORY_OPTIMIZED_TRAINING: bool = False


def set_memory_optimized_training(enabled: bool) -> None:
    """疎行列演算の単精度化と、逆伝播時の再計算を有効にするか設定する。"""
    global _MEMORY_OPTIMIZED_TRAINING
    _MEMORY_OPTIMIZED_TRAINING = bool(enabled)


def use_memory_optimized_training() -> bool:
    """省メモリ学習が有効かを返す。"""
    return _MEMORY_OPTIMIZED_TRAINING


@contextmanager
def _no_cuda_autocast_if_needed(is_cuda_tensor: bool):
    """単精度で実行したい CUDA 演算の間だけ、自動混合精度を無効にする。"""
    if is_cuda_tensor and torch.is_autocast_enabled():
        with torch.amp.autocast("cuda", enabled=False):
            yield
    else:
        yield


def _bsddmm_fp32(mask, q: torch.Tensor, k_t: torch.Tensor):
    """マスクで指定した位置の積を単精度で計算し、疎行列を返す。"""
    q32 = q.float()
    k_t32 = k_t.float()
    try:
        mask32 = mask.astype(torch.float32)
    except AttributeError:
        if hasattr(mask, "val") and mask.val.dtype != torch.float32:
            if hasattr(dglsp, "val_like"):
                mask32 = dglsp.val_like(mask, mask.val.float())
            else:
                mask32 = dglsp.spmatrix(mask.indices(), mask.val.float(), mask.shape)
        else:
            mask32 = mask
    with _no_cuda_autocast_if_needed(q.is_cuda):
        return dglsp.bsddmm(mask32, q32, k_t32)


def _bspmm_fp32(attn, v: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """疎行列と密行列の積を単精度で計算し、指定のデータ型に戻す。"""
    v32 = v.float()
    try:
        attn32 = attn.astype(torch.float32)
    except AttributeError:
        if hasattr(attn, "val") and attn.val.dtype != torch.float32:
            if hasattr(dglsp, "val_like"):
                attn32 = dglsp.val_like(attn, attn.val.float())
            else:
                attn32 = dglsp.spmatrix(attn.indices(), attn.val.float(), attn.shape)
        else:
            attn32 = attn
    with _no_cuda_autocast_if_needed(v.is_cuda):
        y32 = dglsp.bspmm(attn32, v32)
    return y32.to(out_dtype)


class RMSNorm(nn.Module):
    """特徴量の最終軸を二乗平均平方根（RMS）で割って正規化する。"""
    def __init__(self, d: int, p: float = -1.0, eps: float = 1e-8, bias: bool = False):
        """d は特徴次元、eps はゼロ除算を防ぐ微小値。
        0 ≤ p ≤ 1 のときは先頭の int(d × p) 成分で RMS を計算する。bias で加算項を有効にする。
        """
        super().__init__()

        self.d = d
        self.p = p
        self.eps = eps
        self.bias = bias

        self.scale = nn.Parameter(torch.ones(d))

        if self.bias:
            self.offset = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p < 0.0 or self.p > 1.0:
            norm_x = x.norm(2, dim=-1, keepdim=True)
            d_x = self.d
        else:
            # Partial RMSNorm では先頭の成分だけを使ってスケールを求める。
            partial_size = int(self.d * self.p)
            partial_x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)
            norm_x = partial_x.norm(2, dim=-1, keepdim=True)
            d_x = partial_size

        rms_x = norm_x / math.sqrt(d_x)
        x_normed = x / (rms_x + self.eps)

        if self.bias:
            return self.scale * x_normed + self.offset

        return self.scale * x_normed


class IdentityRMSNorm(RMSNorm):
    """RMSNorm の状態辞書と互換性を保ち、入力をそのまま返す。"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # チェックポイント再開時のパラメータ構成を保つため、scale を係数ゼロで計算に含める。
        return x + self.scale.sum().to(dtype=x.dtype) * 0.0


_USE_SILU_ACTIVATION: bool = False


def set_use_silu_activation(use_silu: bool) -> None:
    """MLP の既定の活性化関数を SiLU にするか設定する。"""
    global _USE_SILU_ACTIVATION
    _USE_SILU_ACTIVATION = use_silu


def use_silu_activation() -> bool:
    """SiLU が既定の活性化関数かを返す。"""
    return _USE_SILU_ACTIVATION


def _resolve_activation(act: Optional[str]) -> str:
    if act is None:
        return "silu" if _USE_SILU_ACTIVATION else "relu"
    return act


ACTIVATION = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


def build_mlp(
    in_size: int,
    hidden_size: int,
    out_size: int,
    nb_of_layers: int = 4,
    layer_norm: bool = True,
    act: Optional[str] = None,
) -> nn.Module:
    """指定した層数・活性化関数で MLP を作り、必要に応じて出力に RMSNorm を適用する。"""
    assert nb_of_layers >= 2, "MLPは少なくとも2レイヤー（入力層と出力層）以上で構成される必要があります。"

    act_key = _resolve_activation(act)
    if act_key not in ACTIVATION:
        raise NotImplementedError(f"活性化関数 '{act_key}' はサポートされていません。利用可能: {list(ACTIVATION)}")
    activation = ACTIVATION[act_key]

    layers = [nn.Linear(in_size, hidden_size), activation()]

    for _ in range(nb_of_layers - 2):
        layers.extend([nn.Linear(hidden_size, hidden_size), activation()])

    layers.append(nn.Linear(hidden_size, out_size))

    if layer_norm:
        layers.append(RMSNorm(out_size))

    return nn.Sequential(*layers)


class GatedMLP(nn.Module):
    """入力を 2 つの線形層に通し、片方を活性化してから要素ごとに掛け合わせる。"""
    def __init__(self, in_size: int, hidden_size: int, expansion_factor: int):
        super().__init__()
        self.linear1 = nn.Linear(in_size, expansion_factor * hidden_size)
        self.linear2 = nn.Linear(in_size, expansion_factor * hidden_size)

        activation_cls = nn.SiLU if use_silu_activation() else nn.GELU
        self.activation = activation_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.activation(self.linear1(x))
        right = self.linear2(x)
        return left * right


def build_gated_mlp(
    in_size: int,
    hidden_size: int,
    out_size: int,
    expansion_factor: int = 3,
    layer_norm: bool = True,
) -> nn.Module:
    """Gated MLP と出力層を作る。必要なら入力を RMSNorm で正規化する。"""
    layers = [
        RMSNorm(in_size) if layer_norm else IdentityRMSNorm(in_size),
        GatedMLP(in_size=in_size, hidden_size=hidden_size, expansion_factor=expansion_factor),
        nn.Linear(hidden_size * expansion_factor, out_size),
    ]
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """学習中のサンプル数、和、二乗和から特徴量ごとの平均と標準偏差を求める。"""
    def __init__(
        self,
        size: int,
        max_accumulations: int = 10**5,
        std_epsilon: float = 1e-8,
        name: str = "Normalizer",
        device: Optional[Union[str, torch.device]] = "cuda",
    ):
        super().__init__()
        self.name = name
        self.device = device
        self._max_accumulations = max_accumulations
        self.register_buffer("_std_epsilon", torch.tensor(std_epsilon, dtype=torch.float32, device=device), persistent=False)
        
        # 統計量をバッファに登録し、モデルの移動やチェックポイント保存に含める。
        self.register_buffer("_acc_count", torch.tensor(0.0, device=device))  # 蓄積したサンプル数
        self.register_buffer("_num_accumulations", torch.tensor(0.0, device=device))  # 統計を更新した回数
        self.register_buffer("_acc_sum", torch.zeros((1, size), dtype=torch.float32, requires_grad=False, device=device))
        self.register_buffer("_acc_sum_squared", torch.zeros((1, size), dtype=torch.float32, requires_grad=False, device=device))

    def forward(self, batched_data: torch.Tensor, accumulate: bool = True) -> torch.Tensor:
        """蓄積した統計量で入力を標準化する。指定時は今回のデータも統計に加える。"""
        if accumulate:
            if self._num_accumulations < self._max_accumulations:
                self._accumulate(batched_data.detach())
        return (batched_data - self._mean()) / self._std_with_epsilon()

    def inverse(self, normalized_batch_data: torch.Tensor) -> torch.Tensor:
        """標準化した値を元の単位に戻す。"""
        return normalized_batch_data * self._std_with_epsilon() + self._mean()

    def _accumulate(self, batched_data: torch.Tensor):
        """バッチのサンプル数、和、二乗和を統計に加える。"""
        count = batched_data.shape[0]
        data_sum = torch.sum(batched_data, dim=0, keepdim=True)
        squared_data_sum = torch.sum(batched_data**2, dim=0, keepdim=True)

        self._acc_sum += data_sum
        self._acc_sum_squared += squared_data_sum
        self._acc_count += count
        self._num_accumulations += 1

    def _mean(self) -> torch.Tensor:
        """蓄積したサンプルの平均を返す。"""
        safe_count = torch.max(self._acc_count, torch.tensor(1.0, device=self._acc_count.device))
        return self._acc_sum / safe_count

    def _std_with_epsilon(self) -> torch.Tensor:
        """二乗和と平均から標準偏差を計算し、下限を eps にする。"""
        safe_count = torch.max(self._acc_count, torch.tensor(1.0, device=self._acc_count.device))
        variance = self._acc_sum_squared / safe_count - self._mean() ** 2
        std = torch.sqrt(torch.clamp(variance, min=0.0))
        return torch.max(std, self._std_epsilon)

    def get_variable(self) -> Dict[str, Any]:
        """統計量と正規化の設定を、保存用の辞書として返す。"""
        return {
            "_max_accumulations": self._max_accumulations,
            "_std_epsilon": self._std_epsilon,
            "_acc_count": self._acc_count,
            "_num_accumulations": self._num_accumulations,
            "_acc_sum": self._acc_sum,
            "_acc_sum_squared": self._acc_sum_squared,
            "name": self.name,
        }



def _make_inv_freq(m: int, base: float, device: torch.device) -> torch.Tensor:
    """RoPE の逆周波数を作る。"""
    if m <= 0:
        return torch.empty(0, device=device, dtype=torch.float32)
    step = math.log(base) / max(m, 1)
    return torch.exp(-torch.arange(m, device=device, dtype=torch.float32) * step)


def _apply_rope_with_inv(
    q: torch.Tensor,
    k: torch.Tensor,
    pos: torch.Tensor,
    inv_freq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """位置と逆周波数から角度を求め、クエリとキーに空間 RoPE を適用する。"""
    N, D, H = q.shape
    pos_dimension = pos.shape[1]
    m = D // (pos_dimension * 2)
    if m == 0 or inv_freq.numel() == 0:
        return q, k

    d_rope = pos_dimension * 2 * m
    q_dtype = q.dtype

    pos_f32 = pos[:, :pos_dimension].to(torch.float32)
    inv_freq_f32 = inv_freq.to(pos.device, dtype=torch.float32)
    angles = pos_f32.unsqueeze(-1) * inv_freq_f32.view(1, 1, m)

    if hasattr(torch, "sincos"):
        sin_f32, cos_f32 = torch.sincos(angles)
    else:
        cos_f32, sin_f32 = torch.cos(angles), torch.sin(angles)

    sin = sin_f32.to(dtype=q_dtype, device=q.device)
    cos = cos_f32.to(dtype=q_dtype, device=q.device)

    # 偶数・奇数の成分を対にして回転し、余った成分はそのまま残す。
    def _apply(x: torch.Tensor) -> torch.Tensor:
        part = (
            x[:, :d_rope, :]
            .contiguous()
            .view(N, pos_dimension, 2 * m, H)
            .view(N, pos_dimension, m, 2, H)
        )
        rest = x[:, d_rope:, :]

        even = part[..., 0, :]
        odd = part[..., 1, :]

        cos_b = cos.unsqueeze(-1)
        sin_b = sin.unsqueeze(-1)

        rot_even = even * cos_b - odd * sin_b
        rot_odd = even * sin_b + odd * cos_b

        rot = (
            torch.stack((rot_even, rot_odd), dim=3)
            .reshape(N, pos_dimension, 2 * m, H)
            .reshape(N, d_rope, H)
        )

        out = torch.empty_like(x)
        out[:, :d_rope, :] = rot
        if D > d_rope:
            out[:, d_rope:, :] = rest
        return out

    return _apply(q), _apply(k)


def scaled_query_key_softmax(
    q: torch.Tensor,
    k: torch.Tensor,
    att_mask,
) -> torch.Tensor:
    """クエリとキーの内積をスケーリングし、キー方向に softmax を適用する。"""
    scaling_factor = math.sqrt(k.size(1))
    q = q / scaling_factor

    if att_mask is not None and HAS_DGL_SPARSE:
        if hasattr(att_mask, "val") and att_mask.val.dtype != q.dtype:
            if hasattr(dglsp, "val_like"):
                att_mask = dglsp.val_like(att_mask, att_mask.val.to(q.dtype))
            else:
                # 値だけの置換を使えない場合は、同じ接続で疎行列を作り直す。
                att_mask = dglsp.spmatrix(att_mask.indices(), att_mask.val.to(q.dtype), att_mask.shape)

        if _MEMORY_OPTIMIZED_TRAINING and q.is_cuda and torch.is_autocast_enabled():
            # 自動混合精度の実行中でも、この疎行列積は単精度で計算する。
            attn = _bsddmm_fp32(att_mask, q, k.transpose(1, 0))
        else:
            attn = dglsp.bsddmm(att_mask, q, k.transpose(1, 0))
        attn = attn.softmax()
    else:
        if q.ndim == 3:
            # クエリとキーの形状 [ノード数, ヘッド次元, ヘッド数] を、ノード対ごとのスコアに変換する。
            attn = torch.einsum("idh,jdh->ijh", q, k)
            attn = torch.softmax(attn, dim=1)
        else:
            attn = q @ k.transpose(-2, -1)
            attn = torch.softmax(attn, dim=-1)

    return attn


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    att_mask=None,
    return_attention: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """アテンション重みで値を集約する。接続マスクはヘッド別にも指定できる。"""
    if isinstance(att_mask, (list, tuple)):
        if q.ndim < 3:
            raise ValueError("head別マスクにはhead次元を持つQ/K/Vが必要です。")
        num_heads = q.size(-1)
        if len(att_mask) != num_heads:
            raise ValueError(
                f"head別マスク数({len(att_mask)})はhead数({num_heads})と一致する必要があります。"
            )

        # 同じマスクを使うヘッドをまとめ、疎行列カーネルの呼び出しを減らす。
        grouped_masks = {}
        for head_index, mask in enumerate(att_mask):
            key = id(mask)
            if key not in grouped_masks:
                grouped_masks[key] = (mask, [])
            grouped_masks[key][1].append(head_index)

        outputs = [None] * num_heads
        attention_groups = []
        for mask, head_indices in grouped_masks.values():
            index = torch.as_tensor(head_indices, dtype=torch.long, device=q.device)
            grouped_output, grouped_attention = scaled_dot_product_attention(
                q.index_select(-1, index),
                k.index_select(-1, index),
                v.index_select(-1, index),
                att_mask=mask,
                return_attention=True,
            )
            for local_index, head_index in enumerate(head_indices):
                outputs[head_index] = grouped_output[..., local_index : local_index + 1]
            attention_groups.append((tuple(head_indices), grouped_attention))

        output = torch.cat(outputs, dim=-1)
        if return_attention:
            return output, attention_groups
        return output

    attn = scaled_query_key_softmax(q, k, att_mask=att_mask)

    if att_mask is not None and HAS_DGL_SPARSE:
        if _MEMORY_OPTIMIZED_TRAINING and v.is_cuda and torch.is_autocast_enabled():
            y = _bspmm_fp32(attn, v, v.dtype)
        else:
            y = dglsp.bspmm(attn, v)
    else:
        if attn.ndim == 3 and v.ndim == 3:
            y = torch.einsum("ijh,jdh->idh", attn, v)
        else:
            y = attn @ v

    if return_attention:
        return y, attn
    else:
        return y


class Attention(nn.Module):
    """マルチヘッド自己アテンション。空間 RoPE と出力ゲートを選択できる。"""
    def __init__(
        self,
        input_dim=512,
        output_dim=512,
        num_heads=4,
        pos_dimension: int = 3,
        use_proj_bias: bool = True,
        use_separate_proj_weight: bool = True,
        use_rope_embeddings: bool = False,
        use_gated_attention: bool = False,
        rope_base: float = 10000.0,
    ):
        super().__init__()

        assert output_dim % num_heads == 0, "出力次元数はアテンションヘッド数で割り切れる必要があります。"

        self.hidden_size = output_dim
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.use_rope_embeddings = use_rope_embeddings
        self.use_gated_attention = use_gated_attention
        self.pos_dimension = pos_dimension
        self.rope_base = rope_base

        self.q_proj = nn.Linear(input_dim, output_dim, bias=use_proj_bias)
        self.k_proj = nn.Linear(input_dim, output_dim, bias=use_proj_bias)
        self.v_proj = nn.Linear(input_dim, output_dim, bias=use_proj_bias)
        self.proj = nn.Linear(output_dim, output_dim, bias=use_proj_bias)

        if self.use_rope_embeddings:
            self.m = self.head_dim // max(self.pos_dimension * 2, 1)
            inv = _make_inv_freq(self.m, self.rope_base, torch.device("cpu"))
            self.register_buffer("rope_inv_freq", inv, persistent=True)
        else:
            self.m = 0
            self.register_buffer("rope_inv_freq", torch.empty(0, dtype=torch.float32), persistent=False)

        if self.use_gated_attention:
            self.gate_proj = nn.Linear(input_dim, output_dim, bias=use_proj_bias)
        else:
            self.gate_proj = None

        # 指定時はクエリ・キー・値が同じ重みパラメータを共有する。
        if not use_separate_proj_weight:
            with torch.no_grad():
                self.k_proj.weight = self.q_proj.weight
                self.v_proj.weight = self.q_proj.weight

    def forward(
        self,
        x: torch.Tensor,
        adj,
        pos: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        if self.use_rope_embeddings and pos is None:
            raise ValueError("RoPE位置埋め込みが有効な場合、ノードの位置座標情報（pos）が必須です。")

        N = x.size(0)
        query, key, value = x, x, x

        q, k, v = map(lambda fn, t: fn(t), [self.q_proj, self.k_proj, self.v_proj], [query, key, value])

        # クエリ・キー・値を [ノード数, ヘッド次元, ヘッド数] に整形する。
        q = q.reshape(N, self.head_dim, self.num_heads)
        k = k.reshape(N, self.head_dim, self.num_heads)
        v = v.reshape(N, self.head_dim, self.num_heads)

        if self.use_rope_embeddings and self.rope_inv_freq.numel() > 0:
            q, k = _apply_rope_with_inv(q, k, pos, self.rope_inv_freq)

        if return_attention:
            y, attn = scaled_dot_product_attention(q, k, v, adj, return_attention=True)
        else:
            y = scaled_dot_product_attention(q, k, v, adj)

        if self.use_gated_attention and self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).reshape(N, self.head_dim, self.num_heads)
            gate = gate.to(dtype=y.dtype, device=y.device)
            y = y * gate

        out = self.proj(y.reshape(N, -1))

        if return_attention:
            return out, attn
        else:
            return out


class Transformer(nn.Module):
    """自己アテンションと Gated MLP に、前置正規化と残差接続を適用する。"""
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_heads: int,
        activation_layer: torch.nn.Module = nn.ReLU,
        use_proj_bias: bool = True,
        use_separate_proj_weight: bool = True,
        use_rope_embeddings: bool = False,
        use_gated_attention: bool = False,
        pos_dimension: int = 3,
        rope_base: float = 10000.0,
    ):
        super().__init__()

        self.use_rope_embeddings = use_rope_embeddings
        self.use_gated_attention = use_gated_attention
        self.pos_dimension = pos_dimension

        self.attention = Attention(
            input_dim=input_dim, output_dim=output_dim, num_heads=num_heads,
            pos_dimension=pos_dimension, use_proj_bias=use_proj_bias,
            use_separate_proj_weight=use_separate_proj_weight,
            use_rope_embeddings=use_rope_embeddings, use_gated_attention=use_gated_attention,
            rope_base=rope_base,
        )

        self.activation = activation_layer()
        self.norm1, self.norm2 = RMSNorm(output_dim), RMSNorm(output_dim)
        # norm2 が入力を正規化するため、Gated MLP 内の RMSNorm は省く。
        self.gated_mlp = build_gated_mlp(
            in_size=output_dim,
            hidden_size=output_dim,
            out_size=output_dim,
            layer_norm=False,
        )

        self.use_adjacency = HAS_DGL_SPARSE
        self.use_activation_checkpointing = _MEMORY_OPTIMIZED_TRAINING

    def forward(
        self,
        x: torch.Tensor,
        adj,
        pos: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        if not self.use_adjacency:
            adj = None

        if self.use_rope_embeddings and pos is None:
            raise ValueError("use_rope_embeddings=True の場合、ノード座標(pos)が必要です。")

        # 重みを返す場合は、逆伝播時の再計算を使わない。
        if return_attention:
            x_, attn = self.attention(self.norm1(x), adj, pos=pos, return_attention=True)
            x = x + x_
            x = x + self.gated_mlp(self.norm2(x))
            return x, attn

        if self.training and self.use_activation_checkpointing and torch.is_grad_enabled():
            def _attn_only(tensor_x: torch.Tensor) -> torch.Tensor:
                return self.attention(self.norm1(tensor_x), adj, pos=pos, return_attention=False)

            def _mlp_only(tensor_x: torch.Tensor) -> torch.Tensor:
                return self.gated_mlp(self.norm2(tensor_x))

            # 中間結果を保持せず、逆伝播でアテンションと MLP を再計算する。
            x = x + checkpoint(_attn_only, x, use_reentrant=False)
            x = x + checkpoint(_mlp_only, x, use_reentrant=False)
        else:
            x = x + self.attention(self.norm1(x), adj, pos=pos, return_attention=False)
            x = x + self.gated_mlp(self.norm2(x))

        return x


class TemporalAttention(nn.Module):
    """前後の潜在特徴量をクロスアテンションで融合する。
    クエリと値には後段、キーには前段の特徴量を使う。
    """
    def __init__(self, hidden_size: int, num_heads: int = 4, use_gate: bool = True):
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size はヘッド数で割り切れる必要があります。"
        self.h = hidden_size
        self.H = num_heads
        self.d = hidden_size // num_heads
        self.use_gate = use_gate

        self.q_proj = nn.Linear(self.h, self.h, bias=True)
        self.k_proj = nn.Linear(self.h, self.h, bias=True)
        self.v_proj = nn.Linear(self.h, self.h, bias=True)
        self.out_proj = nn.Linear(self.h, self.h, bias=True)

        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(2 * self.h, self.h), nn.SiLU(),
                nn.Linear(self.h, self.h), nn.Sigmoid(),
            )

        self.mixer = nn.Sequential(
            nn.Linear(2 * self.h, self.h), nn.SiLU(),
            nn.Linear(self.h, self.h),
        )

    def forward(
        self,
        h_prev: torch.Tensor,  # 前段の特徴量 [N, H]
        h_pred: torch.Tensor,  # 後段の特徴量 [N, H]
        adj: Optional[Any] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N = h_prev.size(0)

        q = self.q_proj(h_pred).reshape(N, self.d, self.H)
        k = self.k_proj(h_prev).reshape(N, self.d, self.H)
        v = self.v_proj(h_pred).reshape(N, self.d, self.H)

        # 疎な接続マスクがなければ、バッチ内のグラフごとに密なアテンションを計算する。
        if adj is None:
            q, k, v = (tensor.permute(2, 0, 1) for tensor in (q, k, v))
            if batch is None:
                y = F.scaled_dot_product_attention(q, k, v)
            else:
                _, counts = torch.unique_consecutive(batch, return_counts=True)
                sizes = counts.tolist()
                y = torch.cat([
                    F.scaled_dot_product_attention(q_local, k_local, v_local)
                    for q_local, k_local, v_local in zip(
                        q.split(sizes, dim=1), k.split(sizes, dim=1), v.split(sizes, dim=1),
                    )
                ], dim=1)
            y = y.permute(1, 2, 0)
        else:
            y = scaled_dot_product_attention(q, k, v, adj)
        out = self.out_proj(y.reshape(N, self.h))

        if self.use_gate:
            g = self.gate(torch.cat([h_pred, h_prev], dim=-1))
            out = g * out
        h_corr = h_prev + out

        fused = h_corr + self.mixer(torch.cat([h_corr, h_prev], dim=-1))
        return fused


class GraphNetBlock(MessagePassing):
    """始点・終点・エッジの特徴量からメッセージを作り、終点ノードに集約する。"""
    def __init__(
        self,
        hidden_size: int,
        nb_of_layers: int = 4,
        layer_norm: bool = True,
        use_rope: bool = False,
        rope_axes: int = 3,
        rope_base: float = 10000.0,
        use_gated_mlp: bool = False,
        use_gate: bool = False,
    ):
        super().__init__(aggr="add", flow="source_to_target")
        
        # エッジ MLP はエッジと両端のノード特徴量を受け取る。
        edge_input_dim = 3 * hidden_size
        # ノード MLP は現在の特徴量とメッセージの総和を受け取る。
        node_input_dim = 2 * hidden_size
        self.hidden_size = hidden_size
        self.use_gated_mlp = use_gated_mlp

        if self.use_gated_mlp:
            self.edge_block = build_gated_mlp(in_size=edge_input_dim, hidden_size=hidden_size, out_size=hidden_size)
            self.node_block = build_gated_mlp(in_size=node_input_dim, hidden_size=hidden_size, out_size=hidden_size)
        else:
            self.edge_block = build_mlp(in_size=edge_input_dim, hidden_size=hidden_size, out_size=hidden_size,
                                        nb_of_layers=nb_of_layers, layer_norm=layer_norm)
            self.node_block = build_mlp(in_size=node_input_dim, hidden_size=hidden_size, out_size=hidden_size,
                                        nb_of_layers=nb_of_layers, layer_norm=layer_norm)

        self.use_rope = use_rope
        self.rope_axes = rope_axes
        self.rope_base = rope_base

        if self.use_rope:
            if rope_axes not in (2, 3):
                raise ValueError("GNN RoPEの空間軸(rope_axes)は2または3である必要があります。")
            self._pair_count = hidden_size // (2 * rope_axes)
            self._rope_dim = self._pair_count * 2 * rope_axes
            if self._pair_count == 0:
                raise ValueError(f"hidden_size={hidden_size} が小さすぎます。RoPE回転を解くには少なくとも 2 * 空間軸 分のチャンネルが必要です。")
            
            inv = torch.arange(self._pair_count, dtype=torch.float32)
            denom = max(float(self._pair_count), 1.0)
            inv = torch.pow(self.rope_base, -inv / denom)
            self.register_buffer("_rope_inv_freq", inv, persistent=False)
        else:
            self._pair_count = 0
            self._rope_dim = 0
            self.register_buffer("_rope_inv_freq", torch.zeros(0), persistent=False)

        self.use_gate = use_gate
        if self.use_gate:
            self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            self.gate_pos = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        size: int = None,
        pos: Optional[torch.Tensor] = None,
        phi: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        row, col = edge_index
        x_i = x[col]  # 終点の特徴量
        x_j = x[row]  # 始点の特徴量

        # RoPE が有効なら、始点の特徴量を終点との相対位置に応じて回転する。
        if self.use_rope:
            if pos is None:
                raise ValueError("use_rope=True の場合、ノード座標 `pos` の提供が必須です。")
            delta_pos = pos[row, : self.rope_axes] - pos[col, : self.rope_axes]
            x_j = self._apply_rope_rel(x_j, delta_pos)

        edge_attr_ = self.edge_update(edge_attr, x_i, x_j)

        x_ = self.propagate(
            edge_index,
            x=x,
            edge_attr=edge_attr_,
            size=(x.size(0), x.size(0)),
            phi=phi,
        )

        edge_attr = edge_attr + edge_attr_
        x = x + x_

        return x, edge_attr

    def edge_update(
        self, edge_attr: torch.Tensor, x_i: torch.Tensor, x_j: torch.Tensor
    ) -> torch.Tensor:
        """現在のエッジと両端の特徴量から、エッジの更新量を求める。"""
        edge_input = torch.cat([edge_attr, x_i, x_j], dim=-1)
        edge_attr = self.edge_block(edge_input)
        return edge_attr

    def message(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """更新後のエッジ特徴量をそのままメッセージとして送る。"""
        return edge_attr

    def update(
        self,
        aggr_out: torch.Tensor,
        x: torch.Tensor,
        phi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """集約したメッセージからノードの更新量を求める。"""
        
        # ゲートが有効なら、ノードの状態と任意の phi でメッセージを重み付けする。
        if self.use_gate:
            gate_logits = self.gate_proj(x)
            if phi is not None:
                phi = phi.view(-1, 1).to(device=gate_logits.device, dtype=gate_logits.dtype)
                gate_logits = gate_logits + phi * self.gate_pos.view(1, -1)
            gate_logits = gate_logits.to(dtype=aggr_out.dtype, device=aggr_out.device)
            gate = torch.sigmoid(gate_logits)
            aggr_out = aggr_out * gate

        node_input = torch.cat([x, aggr_out], dim=-1)
        x = self.node_block(node_input)
        return x

    def _apply_rope_rel(
        self, x_src: torch.Tensor, delta_pos: torch.Tensor
    ) -> torch.Tensor:
        """エッジの相対位置から回転角を求め、始点の特徴量に適用する。"""
        if self._pair_count == 0:
            return x_src

        num_edges, hidden_dim = x_src.shape
        rope_dim = self._rope_dim

        x_rot = x_src[:, :rope_dim]
        x_rest = x_src[:, rope_dim:]

        parts = []
        start = 0
        inv_freq = self._rope_inv_freq
        delta = delta_pos.to(device=x_src.device, dtype=inv_freq.dtype)

        # 空間軸ごとに割り当てた成分を回転する。
        for axis in range(self.rope_axes):
            seg = x_rot[:, start : start + 2 * self._pair_count].reshape(num_edges, self._pair_count, 2)
            theta = delta[:, axis].unsqueeze(1) * inv_freq.unsqueeze(0)
            cos_theta = torch.cos(theta).to(dtype=x_src.dtype)
            sin_theta = torch.sin(theta).to(dtype=x_src.dtype)
            
            even = seg[..., 0]
            odd = seg[..., 1]
            
            rot_even = even * cos_theta - odd * sin_theta
            rot_odd = even * sin_theta + odd * cos_theta
            
            seg_rot = torch.stack([rot_even, rot_odd], dim=-1).reshape(num_edges, 2 * self._pair_count)
            parts.append(seg_rot)
            start += 2 * self._pair_count

        x_rotated = torch.cat(parts, dim=-1)
        return torch.cat([x_rotated, x_rest], dim=-1)
