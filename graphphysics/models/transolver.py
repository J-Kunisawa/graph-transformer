# Transolver++ の実装を翻案・拡張したもの。
# https://github.com/thuml/Transolver_plus/tree/main（2025 年 9 月 17 日取得）

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from graphphysics.models.layers import TemporalAttention, build_mlp


def gumbel_softmax(logits, tau=1, hard=False):
    """Gumbel ノイズを使い、離散的な割り当てを微分可能な重みで近似する。"""
    u = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)

    y = logits + gumbel_noise
    y = y / tau

    y = F.softmax(y, dim=-1)

    # hard=True では順伝播でワンホットを返し、逆伝播では softmax の勾配を使う。
    if hard:
        _, y_hard = y.max(dim=-1)
        y_one_hot = torch.zeros_like(y).scatter_(-1, y_hard.unsqueeze(-1), 1.0)
        y = (y_one_hot - y).detach() + y
    return y


class Physics_Attention_1D_Eidetic(nn.Module):
    """ノードをスライストークンに集約し、トークン間のアテンションの結果をノードに戻す。"""
    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        slice_num=64,
        use_rope_embeddings: bool = False,
        rope_pos_dimension: int = 3,
        rope_base: float = 10000.0,
        use_gated_attention: bool = False,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        
        self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.proj_temperature = nn.Sequential(
            nn.Linear(dim_head, slice_num), nn.GELU(),
            nn.Linear(slice_num, 1), nn.GELU(),
        )
        
        self.use_rope_embeddings = use_rope_embeddings
        self.rope_pos_dimension = rope_pos_dimension
        self.rope_base = rope_base
        self.use_gated_attention = use_gated_attention
        
        if self.use_rope_embeddings:
            if rope_pos_dimension <= 0:
                raise ValueError("use_rope_embeddings=True の場合、rope_pos_dimension は正の整数である必要があります。")
            self.rope_projection = nn.Linear(rope_pos_dimension * 2, dim_head)
        else:
            self.rope_projection = None

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        
        nn.init.orthogonal_(self.in_project_slice.weight)
            
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        
        if self.use_gated_attention:
            self.attn_gate = nn.Sequential(
                nn.Linear(2 * dim_head, dim_head), nn.SiLU(),
                nn.Linear(dim_head, dim_head), nn.Sigmoid(),
            )
        else:
            self.attn_gate = None

    def _rope_features(self, pos: torch.Tensor) -> torch.Tensor:
        """座標から正弦・余弦の位置特徴量を作る。"""
        if self.rope_pos_dimension <= 0:
            return torch.zeros(pos.shape[0], pos.shape[1], 0, device=pos.device, dtype=pos.dtype)
        if pos.size(-1) < self.rope_pos_dimension:
            raise ValueError(f"要求されたRoPE軸数 {self.rope_pos_dimension} に対し、入力の座標次元数が {pos.size(-1)} と不足しています。")
            
        pos_slice = pos[..., : self.rope_pos_dimension]
        log_base = torch.log(torch.tensor(self.rope_base, device=pos.device, dtype=pos.dtype))
        inv_freq = torch.exp(-torch.arange(self.rope_pos_dimension, device=pos.device, dtype=pos.dtype) * log_base / max(self.rope_pos_dimension, 1))
        angles = pos_slice * inv_freq.view(1, 1, self.rope_pos_dimension)
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)

    def forward(self, x, pos=None):
        B, N, C = x.shape  # B はバッチ、N はノード数、C は特徴次元。

        x_mid = (
            self.in_project_x(x)
            .reshape(B, N, self.heads, self.dim_head)
            .permute(0, 2, 1, 3)
            .contiguous()
        )  # [B, ヘッド数, ノード数, ヘッド次元]
        
        # この実装では、座標から作った位置特徴量を加算する。
        if self.use_rope_embeddings and pos is not None:
            rope_feat = self._rope_features(pos).to(x_mid.dtype)
            rope_proj = self.rope_projection(rope_feat)
            x_mid = x_mid + rope_proj.unsqueeze(1)

        # 学習中はノイズを加え、評価時は入力だけから割り当て重みを求める。
        temperature = self.proj_temperature(x_mid) + self.bias
        temperature = torch.clamp(temperature, min=0.01)
        logits = self.in_project_slice(x_mid)
        if self.training:
            # 半精度の丸めによる対数の発散を避けるため、ノイズを単精度以上で生成する。
            sampling_logits = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
            slice_weights = gumbel_softmax(sampling_logits, temperature).to(logits.dtype)
        else:
            slice_weights = F.softmax(logits / temperature, dim=-1)

        # DDP のランク間でトークンを混ぜず、各サンプル内の重みで正規化する。
        slice_norm = slice_weights.sum(2)
            
        # ノード特徴量の重み付き平均でスライストークンを作る。
        slice_token = torch.einsum("bhnc,bhng->bhgc", x_mid, slice_weights).contiguous()
        slice_token = slice_token / (slice_norm.unsqueeze(-1) + 1e-5)

        # ノード間の全結合ではなく、スライストークン間でアテンションを計算する。
        q_slice_token = self.to_q(slice_token)
        k_slice_token = self.to_k(slice_token)
        v_slice_token = self.to_v(slice_token)
        out_slice_token = F.scaled_dot_product_attention(
            q_slice_token, k_slice_token, v_slice_token
        )
        
        if self.attn_gate is not None:
            gate_input = torch.cat([slice_token, out_slice_token], dim=-1)
            gate = self.attn_gate(gate_input)
            out_slice_token = gate * out_slice_token

        # 同じ割り当て重みを使い、トークンの出力を各ノードに戻す。
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice_token, slice_weights)
        out_x = rearrange(out_x, "b h n d -> b n (h d)")
        return self.to_out(out_x)


class Transolver_plus_block(nn.Module):
    """スライスアテンションと MLP を、前置正規化と残差接続で組み合わせる。"""
    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        dropout: float,
        act="gelu",
        mlp_ratio=4,
        last_layer=False,
        out_dim=1,
        slice_num=32,
        use_rope_embeddings: bool = False,
        rope_pos_dimension: int = 3,
        rope_base: float = 10000.0,
        use_gated_attention: bool = False,
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = Physics_Attention_1D_Eidetic(
            hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
            dropout=dropout, slice_num=slice_num, use_rope_embeddings=use_rope_embeddings,
            rope_pos_dimension=rope_pos_dimension, rope_base=rope_base, use_gated_attention=use_gated_attention,
        )
        self.ln_2 = nn.LayerNorm(hidden_dim)
        
        self.mlp = build_mlp(
            in_size=hidden_dim, hidden_size=hidden_dim * mlp_ratio, out_size=hidden_dim,
            nb_of_layers=2, layer_norm=False, act=act,
        )
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx, pos=None):
        # 学習時は中間結果を保持せず、逆伝播で再計算する。
        if self.training:
            fx = checkpoint(lambda z: self.Attn(z, pos), self.ln_1(fx), use_reentrant=True) + fx
        else:
            fx = fx + self.Attn(self.ln_1(fx), pos)
            
        if self.training:
            fx = checkpoint(self.mlp, self.ln_2(fx), use_reentrant=True) + fx
        else:
            fx = self.mlp(self.ln_2(fx)) + fx
            
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        else:
            return fx


class Model(nn.Module):
    """不規則なメッシュ上の物理量を予測する Transolver++ モデル。"""
    def __init__(
        self,
        space_dim=1,
        n_layers=5,
        n_hidden=256,
        dropout=0,
        n_head=8,
        act="gelu",
        mlp_ratio=1,
        fun_dim=1,
        out_dim=1,
        slice_num=32,
        ref=8,
        unified_pos=False,
        use_rope_embeddings: bool = False,
        use_gated_attention: bool = False,
        rope_pos_dimension: int = 3,
        rope_base: float = 10000.0,
        use_temporal_block: bool = False,
    ):
        super(Model, self).__init__()
        self.__name__ = "UniPDE_3D"
        self.ref = ref  # 参照格子の軸ごとの点数
        self.unified_pos = unified_pos
        self.use_rope_embeddings = use_rope_embeddings
        self.use_gated_attention = use_gated_attention
        self.rope_pos_dimension = rope_pos_dimension
        self.rope_base = rope_base
        self.use_temporal_block = use_temporal_block
        if unified_pos:
            grid = torch.meshgrid(
                torch.linspace(-1.5, 1.5, ref),
                torch.linspace(0, 2, ref),
                torch.linspace(-4, 4, ref),
                indexing="ij",
            )
            self.register_buffer("reference_grid", torch.stack(grid, dim=-1).reshape(-1, 3), persistent=False)
        
        # unified_pos が有効な場合は、各ノードから参照格子の ref³ 点への距離を入力に加える。
        if self.unified_pos:
            self.preprocess = build_mlp(
                in_size=fun_dim + self.ref * self.ref * self.ref, hidden_size=n_hidden * 2,
                out_size=n_hidden, nb_of_layers=2, layer_norm=False, act=act,
            )
        else:
            self.preprocess = build_mlp(
                in_size=fun_dim + space_dim, hidden_size=n_hidden * 2,
                out_size=n_hidden, nb_of_layers=2, layer_norm=False, act=act,
            )

        self.n_hidden = n_hidden
        self.space_dim = space_dim
        self.embedding = nn.Linear(3, n_hidden)
        
        block_kwargs = dict(
            num_heads=n_head, hidden_dim=n_hidden, dropout=dropout, act=act,
            mlp_ratio=mlp_ratio, out_dim=out_dim, slice_num=slice_num,
            use_rope_embeddings=use_rope_embeddings, rope_pos_dimension=rope_pos_dimension,
            rope_base=rope_base, use_gated_attention=use_gated_attention,
        )
        
        # 時間補正を使う場合は、その後で出力次元に変換する。
        if self.use_temporal_block:
            self.blocks = nn.ModuleList([Transolver_plus_block(**block_kwargs, last_layer=False) for _ in range(n_layers)])
            self.output_proj = nn.Linear(n_hidden, out_dim)
        else:
            self.blocks = nn.ModuleList([Transolver_plus_block(**block_kwargs, last_layer=(_ == n_layers - 1)) for _ in range(n_layers)])
            self.output_proj = None
            
        # 全ノードに共通の学習可能なバイアス。
        self.placeholder = nn.Parameter((1 / (n_hidden)) * torch.rand(n_hidden, dtype=torch.float))
        
        self.temporal_block = (
            TemporalAttention(hidden_size=n_hidden, num_heads=n_head, use_gate=use_gated_attention)
            if self.use_temporal_block
            else None
        )

    def get_grid(self, my_pos):
        """各ノードから 3 次元参照格子の各点までの距離を返す。"""
        if my_pos.shape[-1] != 3:
            raise ValueError("unified_pos=True の場合、Transolver には3次元の pos が必要です。")
        grid = self.reference_grid.to(my_pos)
        return torch.linalg.vector_norm(my_pos.unsqueeze(-2) - grid, dim=-1)

    def forward(self, x, pos, condition):
        if self.use_rope_embeddings and pos is None:
            raise ValueError("use_rope_embeddings=True の場合は Transolver にノード位置座標（pos）を渡す必要があります。")
            
        if self.unified_pos:
            if pos is None:
                raise ValueError("unified_pos=True の場合、Transolver には pos が必要です。")
            new_pos = self.get_grid(pos).to(x)
            x = torch.cat((x, new_pos), dim=-1)

        fx = self.preprocess(x)
        fx = fx + self.placeholder[None, None, :]

        # 条件ベクトルが渡された場合だけ、全ノードに同じ埋め込みを加える。
        if condition is not None:
            condition = self.embedding(condition).unsqueeze(1)
            fx = fx + condition

        prev_fx = fx
        for block in self.blocks:
            prev_fx = fx
            fx = block(fx, pos=pos)
            
        # 最後の 2 つの潜在表現を、サンプルごとに融合する。
        if self.temporal_block is not None:
            fused = []
            for b in range(fx.size(0)):
                fused.append(self.temporal_block(prev_fx[b], fx[b], None))
            fx = torch.stack(fused, dim=0)
            fx = self.output_proj(fx)
        elif self.output_proj is not None:
            fx = self.output_proj(fx)
            
        return fx
