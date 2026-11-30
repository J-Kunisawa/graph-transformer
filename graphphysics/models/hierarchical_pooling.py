from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn.pool.select import SelectTopK
from torch_geometric.nn.unpool import knn_interpolate
from torch_geometric.transforms import KNNGraph


class UpSampler(nn.Module):
    """粗いメッシュの特徴量を、k 近傍補間で元のメッシュに戻す。"""
    def __init__(self, d_in: int, d_out: int, k: int = 6):
        super().__init__()
        self.k = k
        self.lin = nn.Linear(d_in, d_out)

    @torch.compiler.disable
    def forward(
        self,
        x_coarse: torch.Tensor,  # 粗いメッシュの特徴量 [C, d_in]
        pos_coarse: torch.Tensor,  # 粗いメッシュの座標 [C, 座標次元]
        pos_fine: torch.Tensor,  # 元のメッシュの座標 [N, 座標次元]
        batch_coarse: Optional[torch.Tensor] = None,  # 粗いノードの所属グラフ
        batch_fine: Optional[torch.Tensor] = None,  # 元のノードの所属グラフ
    ) -> torch.Tensor:
        
        # バッチ内の同じグラフに属するノードを使って補間する。
        interp = knn_interpolate(
            x=x_coarse,
            pos_x=pos_coarse,
            pos_y=pos_fine,
            batch_x=batch_coarse,
            batch_y=batch_fine,
            k=self.k,
        )
        
        return self.lin(interp)


class DownSampler(nn.Module):
    """スコアの高いノードを残し、粗いメッシュを作る。"""
    def __init__(self, d_in: int, d_out: int, ratio: float | int = 0.25):
        super().__init__()

        self.lin = nn.Linear(d_in, d_out)

        self.select = SelectTopK(d_in, ratio=ratio, act=nn.Sigmoid())
        
        # 残ったノードを、近い 6 ノードとの接続で結び直す。
        self.remesher = KNNGraph(k=6, force_undirected=True)

    @torch.compiler.disable
    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        attn: Optional[torch.Tensor] = None,  # スコア計算に使う特徴量。省略時は x。
    ) -> Batch:

        attn = x if attn is None else attn
        
        select_out = self.select(attn, batch)
        perm = select_out.node_index

        # 選んだノードの特徴量にスコアを掛け、出力次元に変換する。
        x_c = self.lin(x[perm] * select_out.weight.unsqueeze(-1))
        pos_c = pos[perm]
        batch_c = batch[perm]

        coarse_graph = Batch(
            x=x_c,
            batch=batch_c,
            pos=pos_c,
        )

        return self.remesher(coarse_graph)
