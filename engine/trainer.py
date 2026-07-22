"""Training, validation, source pretraining, and target adaptation."""

import copy
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from configs.default_config import (
    SAVE_SOURCE_MODEL_FILE,
    SOURCE_MAX_EPOCHS,
    SOURCE_PATIENCE,
    TARGET_MAX_EPOCHS,
    TARGET_PATIENCE,
    TRANSFER_MODE,
)
from data_pipeline.dataset import (
    apply_norm_to_dataset,
    compute_stats_from_indices,
    make_loader,
    make_subset,
)
from data_pipeline.sampling_point_split import (
    _natural_sampling_point_key,
    assert_dataset_alignment,
    print_sampling_point_split,
    split_train_val_test_by_sampling_point,
)
from engine.early_stopping import EarlyStopping
from models.fmc_convnext import InnovativeConvNeXt_T_Regressor
from utils.deployment import (
    bytes_to_mb,
    clean_state_dict_for_loading,
    estimate_flops,
    estimate_model_memory,
    measure_edge_deployment_metrics,
    measure_inference_time,
)
from utils.runtime import cleanup_resources, print_memory_usage
from utils.metrics import calculate_regression_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULT_DIR = "outputs/source_pretrain_target_sampling_point_isolated_edge_metrics"


def configure_engine(result_dir, transfer_mode="all", save_source_model_file=True):
    """Apply CLI-selected runtime settings without changing experiment logic."""
    global RESULT_DIR, TRANSFER_MODE, SAVE_SOURCE_MODEL_FILE
    RESULT_DIR = str(result_dir)
    TRANSFER_MODE = transfer_mode
    SAVE_SOURCE_MODEL_FILE = bool(save_source_model_file)

class InnovativeConvNeXtTrainer:
    def __init__(self, model, device, model_name="Innovative-ConvNeXt-T"):
        self.model = model
        self.device = device
        self.model_name = model_name
        self.scaler = GradScaler()
        self.use_distillation = True
        self.initial_domain_gap = None
        self.training_stats = {
            'total_training_time': 0.0,
            'avg_epoch_time': 0.0,
            'total_epochs': 0,
            'best_r2': -float('inf'),
            'uncertainties': [],
            'kernel_distributions': [],
            'inference_times': [],
            'domain_gap_metrics': [],
            'epoch_training_times': [],
            'total_compute_time': 0.0,
            'model_params': 0,
            'flops': 0,
            'memory_metrics': {},
        }


        self.calculate_model_params()

    def calculate_model_params(self):
        """计算模型参数量、权重内存和计算量。"""
        memory_metrics = estimate_model_memory(self.model)

        self.training_stats['model_params'] = {
            'total_params': memory_metrics['total_params'],
            'total_params_million': memory_metrics['total_params_million'],
            'trainable_params': memory_metrics['trainable_params'],
            'trainable_params_million': memory_metrics['trainable_params_million'],
            'param_memory_actual_MB': memory_metrics['param_memory_actual_MB'],
            'buffer_memory_actual_MB': memory_metrics['buffer_memory_actual_MB'],
            'model_memory_actual_MB': memory_metrics['model_memory_actual_MB'],
            'model_memory_actual_GB': memory_metrics['model_memory_actual_GB'],
            'param_memory_fp32_MB': memory_metrics['param_memory_fp32_MB'],
            'param_memory_fp32_GB': memory_metrics['param_memory_fp32_GB'],
            'param_memory_fp16_MB': memory_metrics['param_memory_fp16_MB'],
            'param_memory_fp16_GB': memory_metrics['param_memory_fp16_GB'],
        }
        self.training_stats['memory_metrics'] = memory_metrics


        try:

            sample_input = torch.randn(1, 3, 224, 224).to(self.device)
            flops = self.estimate_flops(sample_input)
            self.training_stats['flops'] = flops
        except:
            self.training_stats['flops'] = 0

        return self.training_stats['model_params']

    def estimate_flops(self, sample_input):
        """Estimate model FLOPs using the shared deployment utility."""
        return estimate_flops(self.model, sample_input)

    def train_epoch(self, train_loader, optimizer, criterion, epoch=None):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0
        batch_count = 0
        epoch_uncertainties = []
        epoch_kernel_dists = []
        epoch_consistency_losses = []

        start_time = time.time()
        batch_times = []

        for batch_idx, batch in enumerate(train_loader):
            batch_start = time.time()

            images, targets, _ = batch
            images = images.to(self.device)
            targets = targets.to(self.device)

            with autocast():

                outputs, features, uncertainty, kernel_dist, consistency_loss = self.model(
                    images, return_features=True, return_uncertainty=True
                )

                base_loss = criterion(outputs, targets)
                distill_loss, distill_components = self.model.distillation_loss(outputs, images, targets)
                total_loss = base_loss + 0.1 * distill_loss + 0.05 * consistency_loss

                epoch_uncertainties.append(uncertainty.detach().mean().item())
                if isinstance(kernel_dist, torch.Tensor):
                    epoch_kernel_dists.append(kernel_dist.detach().mean(dim=0).cpu().numpy())
                epoch_consistency_losses.append(consistency_loss.detach().item())

            optimizer.zero_grad()
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(optimizer)
            self.scaler.update()

            epoch_loss += total_loss.item()
            batch_count += 1

            batch_time = time.time() - batch_start
            batch_times.append(batch_time)

        epoch_time = time.time() - start_time
        avg_batch_time = np.mean(batch_times)


        self.training_stats['epoch_training_times'].append(epoch_time)
        self.training_stats['total_training_time'] += epoch_time
        self.training_stats['total_epochs'] += 1

        if epoch_uncertainties:
            self.training_stats['uncertainties'].append(np.mean(epoch_uncertainties))
        if epoch_kernel_dists:
            self.training_stats['kernel_distributions'].append(np.mean(epoch_kernel_dists, axis=0))

        training_info = {
            'epoch_loss': epoch_loss / batch_count if batch_count > 0 else 0.0,
            'epoch_time': epoch_time,
            'avg_batch_time': avg_batch_time,
            'avg_uncertainty': np.mean(epoch_uncertainties) if epoch_uncertainties else 0,
            'avg_consistency_loss': np.mean(epoch_consistency_losses) if epoch_consistency_losses else 0,
            'throughput': len(train_loader.dataset) / epoch_time if epoch_time > 0 else 0
        }

        return training_info

    def evaluate(self, dataloader, dataset=None, source_dataloader=None):
        """评估模型性能"""
        self.model.eval()
        all_preds_norm = []
        all_targets_norm = []
        all_uncertainties = []


        inference_times = []
        batch_sizes = []

        with torch.no_grad():
            for batch in dataloader:
                images, targets, _ = batch
                images = images.to(self.device)
                batch_size = images.size(0)
                batch_sizes.append(batch_size)


                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start_time = time.time()

                with autocast():

                    outputs, features, uncertainty, kernel_dist, _ = self.model(
                        images, return_features=True, return_uncertainty=True
                    )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_time = time.time() - start_time

                preds = outputs.cpu().numpy()


                inference_times.extend([inference_time] * batch_size)

                all_preds_norm.extend(preds)
                all_targets_norm.extend(targets.numpy())
                all_uncertainties.extend(uncertainty.cpu().numpy().flatten())


        inference_times = np.array(inference_times)
        avg_inference_time = np.mean(inference_times)
        std_inference_time = np.std(inference_times)
        avg_inference_time_per_image = avg_inference_time / np.mean(batch_sizes) if batch_sizes else 0


        total_inference_time = np.sum(inference_times)


        inference_metrics = {
            'avg_inference_time_per_batch_ms': avg_inference_time * 1000,
            'std_inference_time_per_batch_ms': std_inference_time * 1000,
            'avg_inference_time_per_image_ms': avg_inference_time_per_image * 1000,
            'total_images': len(all_preds_norm),
            'total_inference_time': total_inference_time
        }

        self.training_stats['inference_times'].append(inference_metrics)


        normalized_metrics = calculate_regression_metrics(all_targets_norm, all_preds_norm)
        r2 = normalized_metrics["r2"]
        mae = normalized_metrics["mae"]
        rmse = normalized_metrics["rmse"]
        mape = normalized_metrics["mape"]


        if r2 > self.training_stats['best_r2']:
            self.training_stats['best_r2'] = r2


        domain_gap_reduction = None
        if source_dataloader is not None:
            domain_gap_reduction = self.calculate_domain_gap_reduction(
                source_dataloader, dataloader
            )
            if domain_gap_reduction is not None:
                self.training_stats['domain_gap_metrics'].append(domain_gap_reduction)


        self.training_stats['total_compute_time'] = (
                self.training_stats['total_training_time'] +
                total_inference_time
        )

        result = {
            'r2_norm': r2,
            'mae_norm': mae,
            'rmse_norm': rmse,
            'mape_norm': mape,
            'uncertainties': all_uncertainties,
            'inference_time': inference_metrics,
            'domain_gap_reduction': domain_gap_reduction,
            'model_params': self.training_stats['model_params'],
        }

        if dataset is not None:
            all_preds_original = dataset.denormalize(all_preds_norm)
            all_targets_original = dataset.denormalize(all_targets_norm)

            original_metrics = calculate_regression_metrics(all_targets_original, all_preds_original)
            r2_original = original_metrics["r2"]
            mae_original = original_metrics["mae"]
            rmse_original = original_metrics["rmse"]
            mape_original = original_metrics["mape"]

            result.update({
                'r2_original': r2_original,
                'mae_original': mae_original,
                'rmse_original': rmse_original,
                'mape_original': mape_original,
                'predictions_original': all_preds_original,
                'targets_original': all_targets_original,
            })

        return result

    def calculate_domain_gap_reduction(self, source_loader, target_loader):
        """计算域差异减小率"""
        self.model.eval()

        def extract_features(loader):
            features = []
            with torch.no_grad():
                for batch in loader:
                    images, _, _ = batch
                    images = images.to(self.device)
                    with autocast():

                        _, feat, _, _, _ = self.model(images, return_features=True, return_uncertainty=True)
                    # feat shape: [batch_size, channels, 1, 1]
                    feat = feat.view(feat.size(0), -1)
                    features.append(feat.cpu().numpy())
            if not features:
                return np.array([])
            return np.concatenate(features, axis=0)


        source_features = extract_features(source_loader)
        target_features = extract_features(target_loader)

        if len(source_features) == 0 or len(target_features) == 0:
            print("警告: 无法提取特征进行域差异计算")
            return None


        def mmd(x, y):
            x = x.reshape(x.shape[0], -1)
            y = y.reshape(y.shape[0], -1)

            xx = np.dot(x, x.T)
            yy = np.dot(y, y.T)
            xy = np.dot(x, y.T)


            all_distances = []
            for i in range(min(100, len(x))):
                for j in range(min(100, len(y))):
                    all_distances.append(np.linalg.norm(x[i] - y[j]))
            if all_distances:
                sigma = np.median(all_distances)
                gamma = 1.0 / (2 * (sigma ** 2 + 1e-8))
            else:
                gamma = 1.0

            k_xx = np.exp(-gamma * (np.diag(xx)[:, None] + np.diag(xx)[None, :] - 2 * xx))
            k_yy = np.exp(-gamma * (np.diag(yy)[:, None] + np.diag(yy)[None, :] - 2 * yy))
            k_xy = np.exp(-gamma * (np.diag(xx)[:, None] + np.diag(yy)[None, :] - 2 * xy))

            mmd_value = np.sqrt(max(0, k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()))
            return mmd_value


        try:
            current_gap = mmd(source_features, target_features)
        except Exception as e:
            print(f"计算MMD时出错: {e}")
            return None


        if not hasattr(self, 'initial_domain_gap') or self.initial_domain_gap is None:
            self.initial_domain_gap = current_gap
            reduction_rate = 0.0
        else:
            reduction_rate = (self.initial_domain_gap - current_gap) / (self.initial_domain_gap + 1e-8) * 100

        return {
            'initial_gap': float(self.initial_domain_gap),
            'current_gap': float(current_gap),
            'reduction_rate': float(reduction_rate)
        }

    def measure_inference_time(self, dataloader, num_warmup=10, num_iterations=100):
        """Measure inference time through the shared deployment utility."""
        metrics = measure_inference_time(
            self.model,
            dataloader,
            self.device,
            num_warmup=num_warmup,
            num_iterations=num_iterations,
        )
        self.training_stats["inference_times"].append(metrics)
        return metrics

    def measure_edge_deployment_metrics(
        self, dataloader, num_warmup=20, num_iterations=100, use_amp=True
    ):
        """Measure deployment characteristics through the shared utility."""
        metrics = measure_edge_deployment_metrics(
            self.model,
            dataloader,
            self.device,
            num_warmup=num_warmup,
            num_iterations=num_iterations,
            use_amp=use_amp,
        )
        self.training_stats["memory_metrics"] = metrics
        return metrics

    def get_performance_summary(self):
        """获取性能摘要"""
        if not self.training_stats['epoch_training_times']:
            return "尚无训练数据"

        avg_epoch_time = np.mean(self.training_stats['epoch_training_times'])
        total_time = self.training_stats['total_training_time']

        latest_inference = self.training_stats['inference_times'][-1] if self.training_stats[
            'inference_times'] else None
        latest_domain_gap = self.training_stats['domain_gap_metrics'][-1] if self.training_stats[
            'domain_gap_metrics'] else None
        model_params = self.training_stats.get('model_params', {})

        summary = {
            'model_name': self.model_name,
            'model_parameters': {
                'total_params_million': model_params.get('total_params_million', 0),
                'trainable_params_million': model_params.get('trainable_params_million', 0)
            },
            'training': {
                'total_epochs': len(self.training_stats['epoch_training_times']),
                'total_training_time_hours': total_time / 3600,
                'avg_epoch_time_minutes': avg_epoch_time / 60,
                'best_r2_score': self.training_stats['best_r2']
            },
            'inference': {
                'avg_time_per_image_ms': latest_inference['avg_time_per_image_ms'] if latest_inference else None,
            } if latest_inference else None,
            'domain_adaptation': {
                'domain_gap_reduction_percent': latest_domain_gap['reduction_rate'] if latest_domain_gap else None,
                'initial_domain_gap': latest_domain_gap['initial_gap'] if latest_domain_gap else None,
                'current_domain_gap': latest_domain_gap['current_gap'] if latest_domain_gap else None
            } if latest_domain_gap else None,
            'uncertainty': {
                'avg_uncertainty': np.mean(self.training_stats['uncertainties'][-10:]) if self.training_stats[
                    'uncertainties'] else None,
                'uncertainty_trend': 'decreasing' if len(self.training_stats['uncertainties']) > 1 and
                                                     self.training_stats['uncertainties'][-1] <
                                                     self.training_stats['uncertainties'][0] else 'stable'
            }
        }

        return summary

    def print_key_results(self):
        """打印关键结果"""
        summary = self.get_performance_summary()

        print("\n" + "=" * 60)
        print(f" 关键结果报告 - {self.model_name}")
        print("=" * 60)

        print("\n 模型复杂度:")
        print(f"  • 总参数量: {summary['model_parameters']['total_params_million']:.2f} M")

        print("\n 训练时间:")
        print(f"  • 总训练时间: {summary['training']['total_training_time_hours']:.2f} 小时")
        print(f"  • 训练轮数: {summary['training']['total_epochs']}")

        if summary['inference']:
            print("\n 推理性能:")
            print(f"  • 平均推理时间: {summary['inference']['avg_time_per_image_ms']:.2f} ms/张")

        if summary['domain_adaptation'] and summary['domain_adaptation']['domain_gap_reduction_percent']:
            print("\n 域适应性能:")
            print(f"  • 域差异减小率: {summary['domain_adaptation']['domain_gap_reduction_percent']:.2f}%")

        if summary['uncertainty']['avg_uncertainty']:
            print("\n 不确定性分析:")
            print(f"  • 平均不确定性: {summary['uncertainty']['avg_uncertainty']:.4f}")

        print("\n 最佳性能:")
        print(f"  • 最佳 R² 分数: {summary['training']['best_r2_score']:.4f}")

        print("\n" + "=" * 60)


class InnovativeConvNeXtTrainerWithEarlyStopping(InnovativeConvNeXtTrainer):
    """
    带有早停机制的训练器 - 修改版：不保存模型文件，只保存图表
    """

    def __init__(self, model, device, model_name="Innovative-ConvNeXt-T",
                 early_stopping=None, use_early_stopping=True):
        super().__init__(model, device, model_name)

        self.use_early_stopping = use_early_stopping
        self.early_stopping = early_stopping if early_stopping is not None else EarlyStopping(
            patience=15,
            min_delta=1e-4,
            mode='max',
            verbose=True
        )


        self.training_history = {
            'train_loss': [],
            'val_r2': [],
            'val_mae': [],
            'val_rmse': [],
            'val_mape': [],
            'learning_rates': [],
            'epoch_times': [],
            'best_epoch': 0
        }

        print(f" 早停机制已启用 (patience={self.early_stopping.patience}, min_delta={self.early_stopping.min_delta})")

    def train_with_early_stopping(self, train_loader, val_loader, optimizer, criterion,
                                  num_epochs, scheduler=None, source_loader=None,
                                  fold=None, checkpoint_dir=None):
        """
        使用早停机制训练模型 - 无图版：不生成训练曲线图片，仅保存训练历史JSON数据

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            optimizer: 优化器
            criterion: 损失函数
            num_epochs: 最大训练轮数
            scheduler: 学习率调度器
            source_loader: 源域数据加载器（用于域差异计算）
            fold: 当前折数
            checkpoint_dir: 检查点保存目录（仅用于保存训练历史JSON数据）

        Returns:
            best_val_r2: 最佳验证R²
            best_epoch: 最佳epoch
            actual_epochs: 实际训练的epoch数
        """
        self.model.train()


        self.early_stopping.reset()


        fold_start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        best_val_r2 = -float('inf')
        best_epoch = 0


        history_dir = None
        if checkpoint_dir and fold is not None:
            history_dir = os.path.join(checkpoint_dir, f"history_fold_{fold + 1}")
            os.makedirs(history_dir, exist_ok=True)

        print(f"\n     开始训练 (最大epochs: {num_epochs}, 早停patience: {self.early_stopping.patience})")

        for epoch in range(num_epochs):
            train_result = self.train_epoch(train_loader, optimizer, criterion, epoch)
            train_loss = train_result['epoch_loss']
            epoch_time = train_result['epoch_time']


            current_lr = optimizer.param_groups[0]['lr']
            self.training_history['learning_rates'].append(current_lr)


            val_metrics = self.evaluate(val_loader, val_loader.dataset, source_loader)
            current_val_r2 = val_metrics['r2_original']


            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_r2'].append(current_val_r2)
            self.training_history['val_mae'].append(val_metrics['mae_original'])
            self.training_history['val_rmse'].append(val_metrics['rmse_original'])
            self.training_history['val_mape'].append(val_metrics['mape_original'])
            self.training_history['epoch_times'].append(epoch_time)


            if current_val_r2 > best_val_r2:
                best_val_r2 = current_val_r2
                best_epoch = epoch
                self.training_history['best_epoch'] = best_epoch


            if self.use_early_stopping:
                early_stop = self.early_stopping(current_val_r2, self.model, epoch)


                if self.early_stopping.should_adjust_lr() and scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(current_val_r2)
                        print(
                            f"     ReduceLROnPlateau调整学习率: {current_lr:.2e} -> {optimizer.param_groups[0]['lr']:.2e}")
                    elif hasattr(scheduler, 'get_last_lr'):

                        scheduler.step()

                if early_stop:
                    print(f"     早停于 epoch {epoch + 1}")
                    break
            else:

                if scheduler is not None:
                    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(current_val_r2)
                    else:
                        scheduler.step()


            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == num_epochs - 1:
                progress_msg = (f"    Epoch {epoch + 1}/{num_epochs} - "
                                f"Loss: {train_loss:.4f}, "
                                f"Val R²: {current_val_r2:.4f}, "
                                f"LR: {current_lr:.2e}")

                if self.use_early_stopping and self.early_stopping.counter > 0:
                    progress_msg += f" (早停: {self.early_stopping.counter}/{self.early_stopping.patience})"

                print(progress_msg)


        fold_total_time = time.time() - fold_start_time


        if self.early_stopping.best_model_state is not None:
            self.model.load_state_dict(self.early_stopping.best_model_state)
            self.model = self.model.to(self.device)
            print(
                f"     加载最佳模型 (epoch {self.early_stopping.best_epoch + 1}, R²: {self.early_stopping.best_score:.4f})")
        else:
            print("    ️ 未保存最佳模型，使用最终模型")


        if history_dir:
            history_data_path = os.path.join(history_dir, "training_history.json")

            serializable_history = {}
            for key, value in self.training_history.items():
                if isinstance(value, list):
                    if value and isinstance(value[0], (np.floating, np.integer, np.ndarray)):
                        serializable_history[key] = [float(v) if hasattr(v, 'item') else v for v in value]
                    else:
                        serializable_history[key] = value
                else:
                    serializable_history[key] = value

            with open(history_data_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_history, f, indent=2)

            print(f"     训练历史数据已保存: {history_data_path}")


        early_stop_summary = self.early_stopping.summary() if self.use_early_stopping else None
        if torch.cuda.is_available():
            peak_training_vram_allocated_MB = bytes_to_mb(torch.cuda.max_memory_allocated(self.device))
            peak_training_vram_reserved_MB = bytes_to_mb(torch.cuda.max_memory_reserved(self.device))
        else:
            peak_training_vram_allocated_MB = None
            peak_training_vram_reserved_MB = None

        result = {
            'best_val_r2': best_val_r2,
            'best_epoch': best_epoch + 1,
            'actual_epochs': epoch + 1,
            'fold_total_time': fold_total_time,
            'peak_training_vram_allocated_MB': peak_training_vram_allocated_MB,
            'peak_training_vram_reserved_MB': peak_training_vram_reserved_MB,
            'early_stop_summary': early_stop_summary,
        }

        return result

    def plot_training_history(self, save_path=None):
        """
        无图版：不生成训练曲线图片。
        训练历史已在 train_with_early_stopping() 中保存为 JSON。
        """
        return None


def load_source_weights_into_target(model, source_state_dict, transfer_mode=TRANSFER_MODE):
    """将源域最佳权重迁移到目标域模型。

    支持两种模式：
    - all: 完整加载源域模型，包括 regression_head；
    - all_without_head: 加载 backbone + S/P/U/D/G，跳过 regression_head。

    这里会先清理 thop.profile 残留的 total_ops/total_params，避免 strict=True 报 Unexpected key。
    """
    source_state_dict = clean_state_dict_for_loading(source_state_dict)

    if transfer_mode == "all":
        model.load_state_dict(source_state_dict, strict=True)
        print("     已加载源域完整权重: backbone + S/P/U/D/G + regression_head")
        return

    if transfer_mode == "all_without_head":
        target_state = model.state_dict()
        filtered = {}
        skipped = []
        for k, v in source_state_dict.items():
            if k.startswith("regression_head"):
                skipped.append(k)
                continue
            if k in target_state and target_state[k].shape == v.shape:
                filtered[k] = v
            else:
                skipped.append(k)
        target_state.update(filtered)
        model.load_state_dict(target_state, strict=False)
        print(f"     已加载源域部分权重: {len(filtered)} 个参数张量；跳过 regression_head/不匹配项: {len(skipped)}")
        return

    raise ValueError(f"不支持的 TRANSFER_MODE: {transfer_mode}")


def build_transfer_optimizer(model, base_lr_head=1e-4, base_lr_backbone=2e-5, weight_decay=0.05):
    """目标域微调使用分组学习率：head和五模块稍大，backbone稍小。"""
    head_and_modules = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone"):
            backbone_params.append(param)
        else:
            head_and_modules.append(param)

    print("    ️ 目标域微调优化器分组学习率:")
    print(f"       head/modules lr={base_lr_head:.2e}, params={sum(p.numel() for p in head_and_modules)/1e6:.2f}M")
    print(f"       backbone     lr={base_lr_backbone:.2e}, params={sum(p.numel() for p in backbone_params)/1e6:.2f}M")

    return torch.optim.AdamW(
        [
            {"params": head_and_modules, "lr": base_lr_head},
            {"params": backbone_params, "lr": base_lr_backbone},
        ],
        weight_decay=weight_decay,
    )


def train_source_pretrained_model(
        source_train_dataset,
        source_eval_dataset,
        target_column="turbidity",
        batch_size=8,
        source_epochs=SOURCE_MAX_EPOCHS,
        source_test_ratio=0.2,
        source_val_ratio_in_dev=0.2,
        early_stopping_patience=SOURCE_PATIENCE,
        early_stopping_min_delta=1e-4,
        seed=42,
        checkpoint_dir=None,
):
    """阶段1：源域按采样点划分train/val/test，并返回最佳权重与独立测试结果。"""
    print("\n" + "=" * 80)
    print(" 阶段1：源域预训练 FMC-ConvNeXt")
    print("=" * 80)

    assert_dataset_alignment(source_train_dataset, source_eval_dataset, "source")
    source_train_idx, source_val_idx, source_test_idx, source_train_points, source_val_points, source_test_points = \
        split_train_val_test_by_sampling_point(
            source_train_dataset,
            test_ratio=source_test_ratio,
            val_ratio_in_dev=source_val_ratio_in_dev,
            seed=seed,
        )
    print_sampling_point_split(
        "source", source_train_dataset,
        source_train_idx, source_val_idx, source_test_idx,
        train_points=source_train_points,
        val_points=source_val_points,
        test_points=source_test_points,
    )
    src_mean, src_std = compute_stats_from_indices(source_train_dataset, source_train_idx)
    apply_norm_to_dataset(source_train_dataset, src_mean, src_std)
    apply_norm_to_dataset(source_eval_dataset, src_mean, src_std)

    print(f"  源域 train/val/test images: {len(source_train_idx)} / {len(source_val_idx)} / {len(source_test_idx)}")
    print(f"  源域标准化参数仅由 source_train 计算: mean={src_mean:.4f}, std={src_std:.4f}")

    source_train_subset = make_subset(source_train_dataset, source_train_idx)
    source_val_subset = make_subset(source_eval_dataset, source_val_idx)
    source_test_subset = make_subset(source_eval_dataset, source_test_idx)

    source_train_loader = make_loader(source_train_subset, batch_size=batch_size, shuffle=True, seed=seed)
    source_val_loader = make_loader(source_val_subset, batch_size=batch_size, shuffle=False, seed=seed)
    source_test_loader = make_loader(source_test_subset, batch_size=batch_size, shuffle=False, seed=seed)

    model = InnovativeConvNeXt_T_Regressor(num_classes=1, pretrained=True).to(DEVICE)
    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
        mode='max',
        verbose=True,
    )
    trainer = InnovativeConvNeXtTrainerWithEarlyStopping(
        model,
        DEVICE,
        model_name="FMC-ConvNeXt-Source-Pretrain",
        early_stopping=early_stopping,
        use_early_stopping=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        threshold=1e-4,
        min_lr=1e-7,
        verbose=True,
    )
    criterion = nn.HuberLoss(delta=1.0)

    training_result = trainer.train_with_early_stopping(
        train_loader=source_train_loader,
        val_loader=source_val_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=source_epochs,
        scheduler=scheduler,
        source_loader=None,
        fold=None,
        checkpoint_dir=checkpoint_dir,
    )

    source_val_metrics = trainer.evaluate(source_val_loader, source_val_subset, source_dataloader=None)
    source_test_metrics = trainer.evaluate(source_test_loader, source_test_subset, source_dataloader=None)

    source_state = clean_state_dict_for_loading({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model_info = trainer.training_stats['model_params']
    source_flops = trainer.training_stats.get('flops', 0)
    inference_time = trainer.measure_inference_time(source_test_loader)
    edge_metrics = trainer.measure_edge_deployment_metrics(source_test_loader)

    source_model_path = None
    if SAVE_SOURCE_MODEL_FILE:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        source_model_path = os.path.join(RESULT_DIR, "models", f"source_pretrained_{target_column}_{timestamp}.pth")
        torch.save({
            "model_state_dict": source_state,
            "source_mean": src_mean,
            "source_std": src_std,
            "source_train_indices": source_train_idx,
            "source_val_indices": source_val_idx,
            "source_test_indices": source_test_idx,
            "source_train_sampling_points": sorted(source_train_points, key=_natural_sampling_point_key),
            "source_val_sampling_points": sorted(source_val_points, key=_natural_sampling_point_key),
            "source_test_sampling_points": sorted(source_test_points, key=_natural_sampling_point_key),
            "source_val_metrics": source_val_metrics,
            "source_test_metrics": source_test_metrics,
            "training_result": training_result,
            "edge_deployment_metrics": edge_metrics,
        }, source_model_path)
        print(f"   源域最佳权重已保存: {source_model_path}")

    print("\n   源域预训练完成:")
    print(f"     Val R²:   {source_val_metrics['r2_original']:.4f}")
    print(f"     Val MAE:  {source_val_metrics['mae_original']:.4f}")
    print(f"     Val RMSE: {source_val_metrics['rmse_original']:.4f}")
    print(f"     Val MAPE: {source_val_metrics['mape_original']:.2f}%")
    print(f"     Test R²:   {source_test_metrics['r2_original']:.4f}")
    print(f"     Test MAE:  {source_test_metrics['mae_original']:.4f}")
    print(f"     Test RMSE: {source_test_metrics['rmse_original']:.4f}")
    print(f"     Test MAPE: {source_test_metrics['mape_original']:.2f}%")
    print(f"     实际epochs: {training_result['actual_epochs']}/{source_epochs}")
    print(f"     最佳epoch: {training_result['best_epoch']}")
    print(f"     推理时间: {inference_time['avg_time_per_image_ms']:.2f} ms/张")
    print(f"     Batch=1 FPS: {edge_metrics['edge_fps']:.2f} FPS")
    print(f"     参数量: {model_info['total_params_million']:.2f} M")
    print(f"     参数内存: FP32={edge_metrics['param_memory_fp32_MB']:.2f} MB, FP16={edge_metrics['param_memory_fp16_MB']:.2f} MB")
    if edge_metrics['peak_inference_vram_allocated_MB'] is not None:
        print(f"     推理峰值显存(allocated): {edge_metrics['peak_inference_vram_allocated_MB']:.2f} MB")
        print(f"     推理峰值显存(reserved):  {edge_metrics['peak_inference_vram_reserved_MB']:.2f} MB")

    del model, trainer, optimizer, scheduler, source_train_loader, source_val_loader, source_test_loader
    cleanup_resources()

    return {
        "state_dict": source_state,
        "source_mean": src_mean,
        "source_std": src_std,
        "source_train_indices": source_train_idx,
        "source_val_indices": source_val_idx,
        "source_test_indices": source_test_idx,
        "source_train_sampling_points": sorted(source_train_points, key=_natural_sampling_point_key),
        "source_val_sampling_points": sorted(source_val_points, key=_natural_sampling_point_key),
        "source_test_sampling_points": sorted(source_test_points, key=_natural_sampling_point_key),
        "source_val_metrics": source_val_metrics,
        "source_test_metrics": source_test_metrics,
        "summary": {
            "domain": "source",
            "transfer_mode": "ImageNet-pretrained source-domain training",
            "train_size": len(source_train_idx),
            "val_size": len(source_val_idx),
            "test_size": len(source_test_idx),
            "train_sampling_point_count": len(source_train_points),
            "val_sampling_point_count": len(source_val_points),
            "test_sampling_point_count": len(source_test_points),
            "train_sampling_points": sorted(source_train_points, key=_natural_sampling_point_key),
            "val_sampling_points": sorted(source_val_points, key=_natural_sampling_point_key),
            "test_sampling_points": sorted(source_test_points, key=_natural_sampling_point_key),
            "val_r2": source_val_metrics['r2_original'],
            "val_mae": source_val_metrics['mae_original'],
            "val_rmse": source_val_metrics['rmse_original'],
            "val_mape": source_val_metrics['mape_original'],
            "test_r2": source_test_metrics['r2_original'],
            "test_mae": source_test_metrics['mae_original'],
            "test_rmse": source_test_metrics['rmse_original'],
            "test_mape": source_test_metrics['mape_original'],
            "actual_epochs": training_result['actual_epochs'],
            "best_epoch": training_result['best_epoch'],
            "early_stopped": training_result['early_stop_summary']['early_stopped'] if training_result['early_stop_summary'] else False,
            "training_time_seconds": training_result['fold_total_time'],
            "inference_time_ms": inference_time['avg_time_per_image_ms'],
            "edge_batch1_fps": edge_metrics['edge_fps'],
            "param_memory_fp32_MB": edge_metrics['param_memory_fp32_MB'],
            "param_memory_fp16_MB": edge_metrics['param_memory_fp16_MB'],
            "model_memory_actual_MB": edge_metrics['model_memory_actual_MB'],
            "peak_inference_vram_allocated_MB": edge_metrics['peak_inference_vram_allocated_MB'],
            "peak_inference_vram_reserved_MB": edge_metrics['peak_inference_vram_reserved_MB'],
            "peak_training_vram_allocated_MB": training_result.get('peak_training_vram_allocated_MB'),
            "peak_training_vram_reserved_MB": training_result.get('peak_training_vram_reserved_MB'),
            "domain_gap_reduction": None,
            "model_params_million": model_info['total_params_million'] if model_info else None,
            "flops": source_flops,
            "sampling_point_isolation_verified": True,
        },
        "training_result": training_result,
        "source_model_path": source_model_path,
        "model_info": model_info,
        "flops": source_flops,
        "inference_time": inference_time,
        "edge_deployment_metrics": edge_metrics,
    }


def run_one_target_supervised_sampling_point_isolated(
        domain_name,
        target_train_dataset,
        target_eval_dataset,
        source_eval_dataset,
        source_state_dict,
        batch_size=8,
        test_ratio=0.2,
        val_ratio_in_dev=0.2,
        target_epochs=TARGET_MAX_EPOCHS,
        early_stopping_patience=TARGET_PATIENCE,
        early_stopping_min_delta=1e-4,
        seed=42,
        checkpoint_dir=None,
):
    """阶段2：目标域监督微调。按采样点执行固定train/val/test隔离划分。"""
    print("\n" + "=" * 80)
    print(f" 阶段2：{domain_name} 源域预训练权重初始化 + 目标域监督微调（采样点隔离，无K折）")
    print("=" * 80)

    assert_dataset_alignment(target_train_dataset, target_eval_dataset, domain_name)
    train_indices, val_indices, test_indices, train_points, val_points, test_points = \
        split_train_val_test_by_sampling_point(
            target_train_dataset,
            test_ratio=test_ratio,
            val_ratio_in_dev=val_ratio_in_dev,
            seed=seed,
        )

    print_sampling_point_split(
        domain_name,
        target_train_dataset,
        train_indices,
        val_indices,
        test_indices,
        train_points=train_points,
        val_points=val_points,
        test_points=test_points,
    )
    print("  固定 test sampling points 只用于最终评估，不参与 early stopping。")

    if len(train_indices) < 2 or len(val_indices) < 1 or len(test_indices) < 1:
        raise ValueError(
            f"{domain_name} 划分后样本不足：train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}"
        )

    print_memory_usage(f"{domain_name} 微调开始前")

    tgt_mean, tgt_std = compute_stats_from_indices(target_train_dataset, train_indices)
    apply_norm_to_dataset(target_train_dataset, tgt_mean, tgt_std)
    apply_norm_to_dataset(target_eval_dataset, tgt_mean, tgt_std)
    print(f"    标签标准化仅由 target train 计算: mean={tgt_mean:.4f}, std={tgt_std:.4f}")

    train_subset = make_subset(target_train_dataset, train_indices)
    val_subset = make_subset(target_eval_dataset, val_indices)
    test_subset = make_subset(target_eval_dataset, test_indices)
    source_eval_subset = make_subset(source_eval_dataset, list(range(len(source_eval_dataset))))

    train_loader = make_loader(train_subset, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_subset, batch_size=batch_size, shuffle=False, seed=seed)
    test_loader = make_loader(test_subset, batch_size=batch_size, shuffle=False, seed=seed)
    source_loader = make_loader(source_eval_subset, batch_size=batch_size, shuffle=False, seed=seed)

    model = InnovativeConvNeXt_T_Regressor(num_classes=1, pretrained=True).to(DEVICE)
    load_source_weights_into_target(model, source_state_dict, transfer_mode=TRANSFER_MODE)

    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
        mode='max',
        verbose=True,
    )
    trainer = InnovativeConvNeXtTrainerWithEarlyStopping(
        model,
        DEVICE,
        model_name=f"FMC-ConvNeXt-{domain_name}-SamplingPointIsolated",
        early_stopping=early_stopping,
        use_early_stopping=True,
    )

    print("     计算迁移前源域-目标域特征差异(MMD诊断)...")
    trainer.calculate_domain_gap_reduction(source_loader, val_loader)
    trainer.calculate_domain_gap_reduction(source_loader, val_loader)

    optimizer = build_transfer_optimizer(
        model,
        base_lr_head=1e-4,
        base_lr_backbone=2e-5,
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        threshold=1e-4,
        min_lr=1e-7,
        verbose=True,
    )
    criterion = nn.HuberLoss(delta=1.0)

    try:
        training_result = trainer.train_with_early_stopping(
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            num_epochs=target_epochs,
            scheduler=scheduler,
            source_loader=source_loader,
            fold=0,
            checkpoint_dir=checkpoint_dir,
        )

        val_metrics = trainer.evaluate(val_loader, val_subset, source_dataloader=source_loader)
        test_metrics = trainer.evaluate(test_loader, test_subset, source_dataloader=source_loader)
        inference_metrics = trainer.measure_inference_time(test_loader)
        edge_metrics = trainer.measure_edge_deployment_metrics(test_loader)
        model_info = trainer.training_stats['model_params']
        flops = trainer.training_stats.get('flops', 0)

        current_domain_gap = None
        if 'domain_gap_reduction' in test_metrics and test_metrics['domain_gap_reduction'] is not None:
            current_domain_gap = test_metrics['domain_gap_reduction'].get('reduction_rate', None)

        detail_result = {
            'domain': domain_name,
            'experiment_type': 'Source-pretrained supervised target-domain fine-tuning with sampling-point isolation',
            'transfer_mode': TRANSFER_MODE,
            'target_train_mean': tgt_mean,
            'target_train_std': tgt_std,
            'train_size': len(train_indices),
            'val_size': len(val_indices),
            'test_size': len(test_indices),
            'train_sampling_point_count': len(train_points),
            'val_sampling_point_count': len(val_points),
            'test_sampling_point_count': len(test_points),
            'train_sampling_points': sorted(train_points, key=_natural_sampling_point_key),
            'val_sampling_points': sorted(val_points, key=_natural_sampling_point_key),
            'test_sampling_points': sorted(test_points, key=_natural_sampling_point_key),
            'val_r2': val_metrics['r2_original'],
            'val_mae': val_metrics['mae_original'],
            'val_rmse': val_metrics['rmse_original'],
            'val_mape': val_metrics['mape_original'],
            'test_r2': test_metrics['r2_original'],
            'test_mae': test_metrics['mae_original'],
            'test_rmse': test_metrics['rmse_original'],
            'test_mape': test_metrics['mape_original'],
            'actual_epochs': training_result['actual_epochs'],
            'best_epoch': training_result['best_epoch'],
            'early_stopped': training_result['early_stop_summary']['early_stopped'] if training_result['early_stop_summary'] else False,
            'training_time_seconds': training_result['fold_total_time'],
            'inference_time_ms_per_image': inference_metrics['avg_time_per_image_ms'],
            'edge_batch1_time_ms': edge_metrics['edge_avg_inference_time_ms'],
            'edge_batch1_fps': edge_metrics['edge_fps'],
            'param_memory_fp32_MB': edge_metrics['param_memory_fp32_MB'],
            'param_memory_fp16_MB': edge_metrics['param_memory_fp16_MB'],
            'model_memory_actual_MB': edge_metrics['model_memory_actual_MB'],
            'peak_inference_vram_allocated_MB': edge_metrics['peak_inference_vram_allocated_MB'],
            'peak_inference_vram_reserved_MB': edge_metrics['peak_inference_vram_reserved_MB'],
            'extra_activation_peak_MB': edge_metrics['extra_activation_peak_MB'],
            'peak_training_vram_allocated_MB': training_result.get('peak_training_vram_allocated_MB'),
            'peak_training_vram_reserved_MB': training_result.get('peak_training_vram_reserved_MB'),
            'domain_gap_reduction': current_domain_gap,
            'model_params_million': model_info['total_params_million'] if model_info else None,
            'flops': flops,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'sampling_point_isolation_verified': True,
        }

        summary = {
            'domain': domain_name,
            'transfer_mode': TRANSFER_MODE,
            'train_size': len(train_indices),
            'val_size': len(val_indices),
            'test_size': len(test_indices),
            'train_sampling_point_count': len(train_points),
            'val_sampling_point_count': len(val_points),
            'test_sampling_point_count': len(test_points),
            'train_sampling_points': sorted(train_points, key=_natural_sampling_point_key),
            'val_sampling_points': sorted(val_points, key=_natural_sampling_point_key),
            'test_sampling_points': sorted(test_points, key=_natural_sampling_point_key),
            'val_r2': val_metrics['r2_original'],
            'val_mae': val_metrics['mae_original'],
            'val_rmse': val_metrics['rmse_original'],
            'val_mape': val_metrics['mape_original'],
            'test_r2': test_metrics['r2_original'],
            'test_mae': test_metrics['mae_original'],
            'test_rmse': test_metrics['rmse_original'],
            'test_mape': test_metrics['mape_original'],
            'actual_epochs': training_result['actual_epochs'],
            'best_epoch': training_result['best_epoch'],
            'early_stopped': detail_result['early_stopped'],
            'training_time_seconds': training_result['fold_total_time'],
            'inference_time_ms': inference_metrics['avg_time_per_image_ms'],
            'edge_batch1_fps': edge_metrics['edge_fps'],
            'param_memory_fp32_MB': edge_metrics['param_memory_fp32_MB'],
            'param_memory_fp16_MB': edge_metrics['param_memory_fp16_MB'],
            'model_memory_actual_MB': edge_metrics['model_memory_actual_MB'],
            'peak_inference_vram_allocated_MB': edge_metrics['peak_inference_vram_allocated_MB'],
            'peak_inference_vram_reserved_MB': edge_metrics['peak_inference_vram_reserved_MB'],
            'peak_training_vram_allocated_MB': training_result.get('peak_training_vram_allocated_MB'),
            'peak_training_vram_reserved_MB': training_result.get('peak_training_vram_reserved_MB'),
            'domain_gap_reduction': current_domain_gap,
            'model_params_million': model_info['total_params_million'] if model_info else None,
            'flops': flops,
            'train_indices': train_indices,
            'val_indices': val_indices,
            'test_indices': test_indices,
            'sampling_point_isolation_verified': True,
        }

        print(f"\n   {domain_name} 目标域监督微调完成:")
        print(f"     Val  R²={val_metrics['r2_original']:.4f}, MAE={val_metrics['mae_original']:.4f}, RMSE={val_metrics['rmse_original']:.4f}, MAPE={val_metrics['mape_original']:.2f}%")
        print(f"     Test R²={test_metrics['r2_original']:.4f}, MAE={test_metrics['mae_original']:.4f}, RMSE={test_metrics['rmse_original']:.4f}, MAPE={test_metrics['mape_original']:.2f}%")
        print(f"     实际训练epochs: {training_result['actual_epochs']}/{target_epochs}; 最佳epoch: {training_result['best_epoch']}")
        print(f"     推理时间: {inference_metrics['avg_time_per_image_ms']:.2f} ms/张")
        print(f"     Batch=1 FPS: {edge_metrics['edge_fps']:.2f} FPS")
        print(f"     参数内存: FP32={edge_metrics['param_memory_fp32_MB']:.2f} MB, FP16={edge_metrics['param_memory_fp16_MB']:.2f} MB")
        if edge_metrics['peak_inference_vram_allocated_MB'] is not None:
            print(f"     推理峰值显存(allocated): {edge_metrics['peak_inference_vram_allocated_MB']:.2f} MB")
            print(f"     推理峰值显存(reserved):  {edge_metrics['peak_inference_vram_reserved_MB']:.2f} MB")
        if training_result.get('peak_training_vram_allocated_MB') is not None:
            print(f"     训练峰值显存(allocated): {training_result.get('peak_training_vram_allocated_MB'):.2f} MB")
        if current_domain_gap is not None:
            print(f"     域差异减小率诊断: {current_domain_gap:.2f}%")
        if model_info:
            print(f"     参数量: {model_info['total_params_million']:.2f} M")
        if flops:
            print(f"     FLOPs: {flops / 1e9:.2f} G")

    finally:
        try:
            del model
        except Exception:
            pass
        try:
            del optimizer
        except Exception:
            pass
        try:
            del scheduler
        except Exception:
            pass
        try:
            del trainer
        except Exception:
            pass
        try:
            del train_loader, val_loader, test_loader, source_loader
        except Exception:
            pass
        cleanup_resources()
        print_memory_usage(f"{domain_name} 微调清理后")

    return {
        'summary': summary,
        'detail_result': detail_result,
    }


def save_source_pretrain_target_sampling_point_results(all_results, target_column, patience):
    """保存源域预训练 + 采样点隔离的目标域监督微调（采样点隔离，无K折）结果。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(RESULT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    json_path = os.path.join(results_dir, f"source_pretrain_target_sampling_point_isolated_{target_column}_{timestamp}.json")

    json_results = copy.deepcopy(all_results)
    if 'source_result' in json_results and 'state_dict' in json_results['source_result']:
        json_results['source_result']['state_dict'] = '<stored in memory; see source_model_path if SAVE_SOURCE_MODEL_FILE=True>'

    def convert_np(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, torch.Tensor):
            return '<tensor omitted>'
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False, default=convert_np)


    detail_rows = []
    for domain_name, domain_result in all_results['target_results'].items():
        detail_rows.append(domain_result['detail_result'])
    detail_df = pd.DataFrame(detail_rows)
    detail_csv = os.path.join(results_dir, f"source_pretrain_target_sampling_point_isolated_detail_{target_column}_{timestamp}.csv")
    detail_df.to_csv(detail_csv, index=False, encoding='utf-8-sig')


    summary_rows = []
    summary_items = [('source', all_results['source_result']['summary'])]
    summary_items.extend((domain_name, domain_result['summary']) for domain_name, domain_result in all_results['target_results'].items())
    for domain_name, s in summary_items:
        experiment_type = (
            'Source-domain training with sampling-point isolation'
            if domain_name == 'source'
            else 'Source-pretrained supervised target-domain fine-tuning with sampling-point isolation'
        )
        summary_rows.append({
            '目标域': domain_name,
            '实验类型': experiment_type,
            '迁移方式': s['transfer_mode'],
            'Train采样点数': s['train_sampling_point_count'],
            'Val采样点数': s['val_sampling_point_count'],
            'Test采样点数': s['test_sampling_point_count'],
            'Train图像数': s['train_size'],
            'Val图像数': s['val_size'],
            'Test图像数': s['test_size'],
            'Train采样点ID': ','.join(map(str, s['train_sampling_points'])),
            'Val采样点ID': ','.join(map(str, s['val_sampling_points'])),
            'Test采样点ID': ','.join(map(str, s['test_sampling_points'])),
            'Val R²': f"{s['val_r2']:.4f}",
            'Val MAE': f"{s['val_mae']:.4f}",
            'Val RMSE': f"{s['val_rmse']:.4f}",
            'Val MAPE(%)': f"{s['val_mape']:.2f}",
            'Test R²': f"{s['test_r2']:.4f}",
            'Test MAE': f"{s['test_mae']:.4f}",
            'Test RMSE': f"{s['test_rmse']:.4f}",
            'Test MAPE(%)': f"{s['test_mape']:.2f}",
            '实际epochs': s['actual_epochs'],
            '最佳epoch': s['best_epoch'],
            '是否早停': s['early_stopped'],
            '推理时间(ms/张)': f"{s['inference_time_ms']:.2f}",
            'Batch=1 FPS': f"{s['edge_batch1_fps']:.2f}",
            '参数内存FP32(MB)': f"{s['param_memory_fp32_MB']:.2f}" if s['param_memory_fp32_MB'] is not None else 'N/A',
            '参数内存FP16(MB)': f"{s['param_memory_fp16_MB']:.2f}" if s['param_memory_fp16_MB'] is not None else 'N/A',
            '模型实际内存(MB)': f"{s['model_memory_actual_MB']:.2f}" if s['model_memory_actual_MB'] is not None else 'N/A',
            '推理峰值显存allocated(MB)': f"{s['peak_inference_vram_allocated_MB']:.2f}" if s['peak_inference_vram_allocated_MB'] is not None else 'N/A',
            '推理峰值显存reserved(MB)': f"{s['peak_inference_vram_reserved_MB']:.2f}" if s['peak_inference_vram_reserved_MB'] is not None else 'N/A',
            '训练峰值显存allocated(MB)': f"{s['peak_training_vram_allocated_MB']:.2f}" if s['peak_training_vram_allocated_MB'] is not None else 'N/A',
            '参数量(M)': f"{s['model_params_million']:.2f}" if s['model_params_million'] is not None else 'N/A',
            'FLOPs(G)': f"{s['flops'] / 1e9:.2f}" if s['flops'] else 'N/A',
            '域差异减小率(%)': f"{s['domain_gap_reduction']:.2f}" if s['domain_gap_reduction'] is not None else 'N/A',
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(results_dir, f"source_pretrain_target_sampling_point_isolated_summary_{target_column}_{timestamp}.csv")
    summary_xlsx = os.path.join(results_dir, f"source_pretrain_target_sampling_point_isolated_summary_{target_column}_{timestamp}.xlsx")
    summary_df.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    try:
        summary_df.to_excel(summary_xlsx, index=False)
    except Exception as e:
        print(f"️ 保存 Excel 失败，仅保存 CSV: {e}")
        summary_xlsx = None

    print("\n" + "=" * 80)
    print(" 结果已保存")
    print("=" * 80)
    print(f"  JSON:       {json_path}")
    print(f"  Detail CSV: {detail_csv}")
    print(f"  Summary CSV:{summary_csv}")
    if summary_xlsx:
        print(f"  Summary XLSX:{summary_xlsx}")
    print("\n Summary:")
    print(summary_df.to_string(index=False))

    return {
        'json_path': json_path,
        'detail_csv': detail_csv,
        'summary_csv': summary_csv,
        'summary_xlsx': summary_xlsx,
    }
