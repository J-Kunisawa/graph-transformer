from lightning.pytorch.callbacks import TQDMProgressBar


class ColabProgressBar(TQDMProgressBar):
    """ノートブック向けの進捗表示。学習損失と直近の検証損失を表示する。"""

    def get_metrics(self, trainer, pl_module):
        # 画面に表示する指標だけを絞る。W&B への記録には影響しない。
        metrics = super().get_metrics(trainer, pl_module)
        displayed_metrics = {
            "loss": value
            for name, value in metrics.items()
            if name.startswith("train_") and name.endswith("_step")
        }
        if "val_loss_epoch" in metrics:
            displayed_metrics["val_loss"] = metrics["val_loss_epoch"]
        return displayed_metrics

    def init_validation_tqdm(self):
        """検証用の進捗バーを非表示にする。"""
        bar = super().init_validation_tqdm()
        bar.disable = True
        return bar

    def init_predict_tqdm(self):
        """推論用の進捗バーを非表示にする。"""
        bar = super().init_predict_tqdm()
        bar.disable = True
        return bar

    def init_test_tqdm(self):
        """テスト用の進捗バーを非表示にする。"""
        bar = super().init_test_tqdm()
        bar.disable = True
        return bar
