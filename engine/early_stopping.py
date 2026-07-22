"""Validation-only early stopping."""

class EarlyStopping:
    """
    早停机制 - 在验证集性能不再提升时提前终止训练

    Args:
        patience: 容忍多少个epoch性能没有提升
        min_delta: 最小改善阈值，小于此值视为没有提升
        mode: 'min' 或 'max'，监控指标是越小越好还是越大越好
        verbose: 是否打印早停信息
        patience_lr: 学习率调整的耐心值
    """

    def __init__(self, patience=15, min_delta=1e-4, mode='max', verbose=True, patience_lr=5):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.patience_lr = patience_lr

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        self.best_model_state = None
        self.val_scores = []


        self.lr_counter = 0
        self.lr_adjusted = False

        if mode == 'min':
            self.best_score = float('inf')
            self.compare = lambda current, best: current < best - min_delta
        else:
            self.best_score = -float('inf')
            self.compare = lambda current, best: current > best + min_delta

    def __call__(self, current_score, model=None, epoch=None):
        """
        检查是否应该早停

        Args:
            current_score: 当前epoch的验证分数
            model: 当前模型（用于保存最佳状态）
            epoch: 当前epoch数

        Returns:
            early_stop: 是否应该早停
        """
        self.val_scores.append(current_score)

        if self.compare(current_score, self.best_score):

            self.best_score = current_score
            self.counter = 0
            self.lr_counter = 0
            self.best_epoch = epoch if epoch is not None else len(self.val_scores)


            if model is not None:
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if self.verbose:
                print(f"     验证分数提升: {current_score:.6f} (最佳)")
        else:

            self.counter += 1
            self.lr_counter += 1

            if self.verbose and self.counter % 5 == 0:
                print(
                    f"    ️ 早停计数器: {self.counter}/{self.patience} (当前: {current_score:.6f}, 最佳: {self.best_score:.6f})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"     早停触发! 最佳epoch: {self.best_epoch}, 最佳分数: {self.best_score:.6f}")

        return self.early_stop

    def should_adjust_lr(self):
        """检查是否应该调整学习率"""
        if self.lr_counter >= self.patience_lr:
            self.lr_counter = 0
            return True
        return False

    def get_best_model(self):
        """获取最佳模型状态"""
        return self.best_model_state

    def get_best_epoch(self):
        """获取最佳epoch"""
        return self.best_epoch

    def get_best_score(self):
        """获取最佳分数"""
        return self.best_score

    def reset(self):
        """重置早停状态"""
        self.counter = 0
        self.lr_counter = 0
        self.early_stop = False
        self.best_score = -float('inf') if self.mode == 'max' else float('inf')
        self.best_epoch = 0
        self.best_model_state = None
        self.val_scores = []

    def summary(self):
        """返回早停摘要"""
        return {
            'best_epoch': self.best_epoch,
            'best_score': self.best_score,
            'patience_used': self.counter,
            'total_epochs': len(self.val_scores),
            'early_stopped': self.early_stop
        }
