from typing import List

import numpy as np
import torch
from torch.optim.optimizer import Optimizer


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """学習率を線形に引き上げた後、コサイン曲線で下限まで下げる。"""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup: int,
        max_iters: int,
        min_lr_factor: float = 0.001,
        last_epoch: int = -1,
    ):
        """warmup はウォームアップの更新回数、max_iters は総更新回数。
        min_lr_factor は基準学習率に対する下限の比率。last_epoch は再開時のステップ番号。
        """
        self.warmup = warmup
        self.max_iters = max_iters
        self.min_lr_factor = min_lr_factor
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        """現在のステップで使う、パラメータグループごとの学習率を返す。"""
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        """基準学習率に掛ける係数を、進捗に応じて求める。"""
        epoch += 1  # 現在のステップを 1 始まりにそろえる。

        if epoch <= self.warmup:
            if self.warmup == 0:
                return 1.0
            return float(epoch) / float(self.warmup)

        # ウォームアップ後の進捗を 0〜1 に換算する。
        if self.max_iters <= self.warmup:
            progress = 1.0
        else:
            progress = float(epoch - self.warmup) / float(self.max_iters - self.warmup)
        progress = min(progress, 1.0)  # 総更新回数を超えた場合も、係数を下限に保つ。
        
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        
        lr_factor = self.min_lr_factor + (1.0 - self.min_lr_factor) * cosine_decay
        
        return lr_factor
