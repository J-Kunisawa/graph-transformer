import numpy as np
import torch


class Meter(object):
    """指標を逐次集計するメーターの基底クラス。"""

    def reset(self):
        """集計状態を初期化する。"""
        pass

    def add(self, value):
        """計測値を追加し、集計状態を更新する。"""
        pass

    def value(self):
        """現在の集計値を返す。"""
        pass


class AverageValueMeter(Meter):
    """Welford 法で平均と標本標準偏差を逐次更新する。"""
    def __init__(self):
        super(AverageValueMeter, self).__init__()
        self.reset()

    def add(self, value, n=1):
        """計測値を n 個分の重みで加える。バッチ平均を渡す場合、バッチ内のばらつきは加算しない。"""
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        
        self.val = value
        
        old_n = self.n
        self.n += n

        if self.n == 0:
            self.mean, self.std = np.nan, np.nan
            return

        if old_n == 0:
            self.mean = float(value)
            self.m_s = 0.0
            self.std = np.inf if n == 1 else 0.0  # サンプルが 1 個の場合は未定義として無限大を返す。
        else:
            # 更新前後の平均との差を使い、偏差平方和を増分更新する。
            delta = value - self.mean
            
            self.mean += delta * n / float(self.n)
            
            delta2 = value - self.mean
            
            self.m_s += delta * delta2 * n
            
            # 偏差平方和を n−1 で割り、標本標準偏差を求める。
            if self.n > 1:
                self.std = np.sqrt(self.m_s / (self.n - 1.0))
            else:
                self.std = 0.0

    def value(self) -> Tuple[float, float]:
        """現在の平均と標準偏差をタプルで返す。"""
        return self.mean, self.std

    def reset(self):
        """サンプル数をゼロに戻し、平均と標準偏差を NaN にする。"""
        self.n = 0
        self.val = 0.0
        self.mean = np.nan
        self.m_s = 0.0
        self.std = np.nan
