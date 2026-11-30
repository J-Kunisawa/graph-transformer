from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from graphphysics.models.layers import RMSNorm, build_gated_mlp


class _EncoderBlock(nn.Module):
    """中心ノードとその近傍に対し、自己アテンションを計算する。"""
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.ln2 = RMSNorm(d_model)
        self.ffn = build_gated_mlp(
            in_size=d_model, hidden_size=d_model, out_size=d_model
        )

    def forward(self, x, key_padding_mask=None):
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            key_padding_mask=key_padding_mask,  # パディングされた位置は参照しない。
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class _Encoder(nn.Module):
    """自己アテンションのブロックを重ねる。"""
    def __init__(self, d_model: int, num_heads: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [_EncoderBlock(d_model, num_heads) for _ in range(num_layers)]
        )

    def forward(self, x, key_padding_mask=None):
        for lyr in self.layers:
            x = lyr(x, key_padding_mask=key_padding_mask)
        return x



def _make_undirected(edge_index: torch.Tensor, assume_undirected: bool) -> torch.Tensor:
    """必要に応じて逆向きのエッジを追加する。重複は保持する。"""
    if assume_undirected:
        return edge_index.long()
    e = edge_index.long()
    rev = torch.stack([e[1], e[0]], dim=0)
    return torch.cat([e, rev], dim=1)


def _sorted_by_src(
    edge_index: torch.Tensor, num_nodes: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """エッジを始点順に並べ、始点、終点、各ノードの開始位置を返す。
    row_ptr[i]:row_ptr[i + 1] が、ノード i の隣接リストを指す。
    """
    e = edge_index.long()
    src, dst = e[0], e[1]
    order = torch.argsort(src)
    src_s = src[order]
    dst_s = dst[order]

    counts = torch.bincount(src_s, minlength=num_nodes)
    
    row_ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=e.device)
    row_ptr[1:] = counts.cumsum(0)
    return src_s, dst_s, row_ptr


class SpatialMTP1Hop(nn.Module):
    """中心ノードと 1-hop 近傍を使い、近傍ノードの教師値を予測する補助タスク。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        num_layers: int = 1,
        assume_undirected: bool = True,
        max_neighbors: Optional[int] = None,
    ):
        super().__init__()
        self.enc = _Encoder(d_model, num_heads, num_layers)
        self.in_ln = RMSNorm(d_model)
        self.assume_undirected = assume_undirected
        self.max_neighbors = max_neighbors  # 中心ノードあたりの近傍数の上限

    @torch.no_grad()
    def _cap_neighbors(
        self, dst_s: torch.Tensor, row_ptr: torch.Tensor, centers: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """各中心の隣接リストを取り出す。上限を超えた場合は重複なしで無作為に抽出する。"""
        device = dst_s.device
        B = centers.numel()
        starts = row_ptr[centers]
        ends = row_ptr[centers + 1]
        counts = ends - starts
        
        if self.max_neighbors is None:
            total = int(counts.sum().item())
            out = dst_s.new_empty(total)
            offset = 0
            for b in range(B):
                s, e = int(starts[b].item()), int(ends[b].item())
                if e > s:
                    out[offset : offset + (e - s)] = dst_s[s:e]
                    offset += e - s
            return out, counts

        k = self.max_neighbors
        kept_counts = torch.clamp(counts, max=k)
        total = int(kept_counts.sum().item())
        out = dst_s.new_empty(total)
        offset = 0
        for b in range(B):
            s, e = int(starts[b].item()), int(ends[b].item())
            c = int(counts[b].item())
            kk = min(k, c)
            if kk > 0:
                if c == kk:
                    out[offset : offset + kk] = dst_s[s:e]
                else:
                    perm = torch.randperm(c, device=device)[:kk]
                    out[offset : offset + kk] = dst_s[s + perm]
                offset += kk
        return out, kept_counts

    def forward(
        self,
        H: torch.Tensor,  # ノード特徴量 [N, d_model]
        edge_index: torch.Tensor,  # 接続情報 [2, エッジ数]
        centers: torch.Tensor,  # 選んだ中心ノードの番号 [B]
        out_head: nn.Module,  # 潜在特徴量を教師値の次元に変換する出力ヘッド
        target: torch.Tensor,  # 教師値 [N, y_dim]
        reduction: str = "mean_per_center",
        row_ptr: torch.Tensor | None = None,
        dst_sorted: torch.Tensor | None = None,
        H_neigh: torch.Tensor | None = None,  # 近傍の特徴量。省略時は H。
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        device = H.device
        N, d = H.shape
        centers = centers.to(device=device, dtype=torch.long)

        if centers.numel() == 0:
            zero = H.new_tensor(0.0)
            return zero, {"sp_mtp/centers": H.new_tensor(0), "sp_mtp/pairs": H.new_tensor(0)}

        # 隣接リストの索引が渡されていれば再利用する。
        if (row_ptr is not None) and (dst_sorted is not None):
            row_ptr = row_ptr.to(device)
            dst_s = dst_sorted.to(device)
        else:
            e = _make_undirected(edge_index.to(device), assume_undirected=self.assume_undirected)
            _, dst_s, row_ptr = _sorted_by_src(e, num_nodes=N)

        dst_concat, counts = self._cap_neighbors(dst_s, row_ptr, centers)  # 近傍番号の連結配列と、中心ごとの近傍数を得る。
        B = centers.numel()
        deg = counts
        total_neighbors = int(deg.sum().item())
        
        if total_neighbors == 0:
            zero = H.new_tensor(0.0)
            return zero, {"sp_mtp/centers": torch.tensor(float(B), device=device), "sp_mtp/pairs": H.new_tensor(0)}

        # 各行の先頭に中心ノード、その後に近傍を並べ、空きは -1 で埋める。
        max_deg = int(deg.max().item())
        L = 1 + max_deg
        idx_mat = torch.full((B, L), -1, dtype=torch.long, device=device)
        idx_mat[:, 0] = centers

        pos = torch.arange(max_deg, device=device).unsqueeze(0)
        mask = pos < deg.unsqueeze(1)

        # 近傍を連結した配列から、各行で使う範囲の開始位置を求める。
        pref = torch.zeros_like(deg)
        pref[1:] = deg.cumsum(0)[:-1]
        idx_in_concat = pref.unsqueeze(1) + pos

        nbrs_full = torch.empty(B, max_deg, dtype=torch.long, device=device)
        nbrs_full[mask] = dst_concat[idx_in_concat[mask]]
        idx_mat[:, 1:][mask] = nbrs_full[mask]

        key_padding_mask = idx_mat.eq(-1)

        safe_idx = idx_mat.clamp_min(0)  # -1 を参照しないよう、パディング位置は一時的に 0 にする。
        X = torch.zeros(B, L, d, device=device, dtype=H.dtype)
        
        X[:, 0] = H[safe_idx[:, 0]]

        # 近傍用の特徴量があれば使い、省略時は中心と同じ特徴量を使う。
        neigh_src = H if H_neigh is None else H_neigh
        if max_deg > 0:
            X[:, 1:][mask] = neigh_src[nbrs_full[mask]]

        X = self.in_ln(X)
        X[key_padding_mask] = 0.0

        Z = self.enc(X, key_padding_mask=key_padding_mask)

        # 近傍位置の出力だけを取り出し、対応する教師値と比較する。
        owners = torch.repeat_interleave(torch.arange(B, device=device), deg)  # 各近傍が属する中心の番号 [T]
        targets = idx_mat[:, 1:][mask]
        Z_frontier = Z[:, 1:][mask]

        y_hat = out_head(Z_frontier)
        y_true = target[targets]
        err = (y_hat - y_true).pow(2).mean(dim=-1)  # 中心と近傍のペアごとの平均二乗誤差 [T]

        if reduction == "mean":
            aux_loss = err.mean()
        else:
            # 次数の高い中心に重みが偏らないよう、中心ごとの平均を取ってから全体で平均する。
            loss_sum = torch.zeros(B, device=device, dtype=err.dtype).scatter_add_(
                0, owners, err
            )
            cnt = deg.to(err.dtype).clamp_min(1.0)
            aux_loss = (loss_sum / cnt).mean()

        stats = {
            "sp_mtp/centers": torch.tensor(float(B), device=device),
            "sp_mtp/pairs": torch.tensor(float(total_neighbors), device=device),
            "sp_mtp/mean_pair_loss": err.mean().detach(),
            "sp_mtp/max_deg": torch.tensor(float(max_deg), device=device),
        }
        return aux_loss, stats
