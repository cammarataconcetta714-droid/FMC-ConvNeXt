import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import gc
import copy
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from torchvision import transforms, models
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
import json
from datetime import datetime
import time
from torch.cuda.amp import autocast, GradScaler
import math
import psutil

warnings.filterwarnings('ignore')

# Sampling-point isolation protocol
# All images sharing the same sampling-point identifier are assigned
# exclusively to train, validation, or test. The identifier is extracted
# from the filename prefix before the first supported separator.
# Both hyphen and underscore are supported, e.g., 12-3.jpg -> 12
# and 12_3.bmp -> 12.
DEFAULT_PATH_CONFIG = Path("configs/paths.example.json")

SOURCE_CSV = "data/source/source.csv"
SOURCE_IMG_DIR = "data/source/images"
TARGET_CSV = "data/target1/target1.csv"
TARGET_IMG_DIR = "data/target1/images"
TARGET2_CSV = "data/target2/target2.csv"
TARGET2_IMG_DIR = "data/target2/images"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SOURCE_MAX_EPOCHS = 60
SOURCE_PATIENCE = 15
TARGET_MAX_EPOCHS = 40
TARGET_PATIENCE = 8
GENERATE_FIGURES = False
RESULT_DIR = "outputs/source_pretrain_target_sampling_point_isolated_edge_metrics"


def ensure_output_directories():
    for directory in ("models", "results", "checkpoints"):
        os.makedirs(os.path.join(RESULT_DIR, directory), exist_ok=True)


def cleanup_resources():
    """清理GPU资源和Python内存"""
    import gc
    import torch


    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


    gc.collect()


    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        cached = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"   GPU内存 - 已分配: {allocated:.2f} GB, 缓存: {cached:.2f} GB")


    cpu_memory = psutil.Process().memory_info().rss / 1024 ** 3
    print(f"   CPU内存 - 使用: {cpu_memory:.2f} GB")

    print("   资源清理完成")


def print_memory_usage(stage=""):
    """打印当前内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        cached = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"   [{stage}] GPU内存 - 已分配: {allocated:.2f} GB, 缓存: {cached:.2f} GB")

    cpu_memory = psutil.Process().memory_info().rss / 1024 ** 3
    print(f"   [{stage}] CPU内存 - 使用: {cpu_memory:.2f} GB")


def bytes_to_mb(x):
    """bytes -> MB"""
    if x is None:
        return None
    return float(x) / (1024 ** 2)


def bytes_to_gb(x):
    """bytes -> GB"""
    if x is None:
        return None
    return float(x) / (1024 ** 3)


def estimate_model_memory(model):
    """
    Estimate parameter, buffer, and theoretical weight-storage memory.

    Parameter memory is derived from tensor sizes and dtypes. Peak inference
    memory is measured separately because it also includes activations and
    PyTorch/CUDA runtime allocations.
    """
    param_bytes_actual = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes_actual = sum(b.numel() * b.element_size() for b in model.buffers())
    total_bytes_actual = param_bytes_actual + buffer_bytes_actual

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)


    param_bytes_fp32 = total_params * 4
    param_bytes_fp16 = total_params * 2

    return {
        "total_params": int(total_params),
        "total_params_million": float(total_params / 1e6),
        "trainable_params": int(trainable_params),
        "trainable_params_million": float(trainable_params / 1e6),
        "param_memory_actual_MB": bytes_to_mb(param_bytes_actual),
        "buffer_memory_actual_MB": bytes_to_mb(buffer_bytes_actual),
        "model_memory_actual_MB": bytes_to_mb(total_bytes_actual),
        "model_memory_actual_GB": bytes_to_gb(total_bytes_actual),
        "param_memory_fp32_MB": bytes_to_mb(param_bytes_fp32),
        "param_memory_fp32_GB": bytes_to_gb(param_bytes_fp32),
        "param_memory_fp16_MB": bytes_to_mb(param_bytes_fp16),
        "param_memory_fp16_GB": bytes_to_gb(param_bytes_fp16),
    }


def get_cuda_memory_snapshot(device=DEVICE):
    """返回当前 PyTorch CUDA 显存快照。无 CUDA 时返回 None。"""
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "allocated_MB": None,
            "reserved_MB": None,
            "max_allocated_MB": None,
            "max_reserved_MB": None,
        }
    torch.cuda.synchronize(device)
    return {
        "cuda_available": True,
        "allocated_MB": bytes_to_mb(torch.cuda.memory_allocated(device)),
        "reserved_MB": bytes_to_mb(torch.cuda.memory_reserved(device)),
        "max_allocated_MB": bytes_to_mb(torch.cuda.max_memory_allocated(device)),
        "max_reserved_MB": bytes_to_mb(torch.cuda.max_memory_reserved(device)),
    }


class SpectralAttentionModule(nn.Module):
    """
    光谱注意力模块 - 模拟水下光谱衰减特性
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()

        self.in_channels = in_channels


        self.attenuation_coeff = nn.Parameter(
            torch.tensor([0.8, 0.5, 0.3])
        )


        self.spectral_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )


        if in_channels % 3 == 0:
            group_size = in_channels // 3
            self.band_extractors = nn.ModuleList([
                nn.Conv2d(group_size, group_size, 3, padding=1)
                for _ in range(3)
            ])
        else:
            self.band_extractors = None

        self.lambda_physical = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        batch_size, channels, h, w = x.shape

        base_attention = self.spectral_attention(x)

        if self.band_extractors is not None and channels % 3 == 0:
            group_size = channels // 3
            x_grouped = x.view(batch_size, 3, group_size, h, w)

            attenuation = torch.softmax(self.attenuation_coeff, dim=0)
            attenuation = attenuation.view(1, 3, 1, 1, 1)

            spectral_weighted = x_grouped * attenuation

            processed_groups = []
            for i in range(3):
                group = spectral_weighted[:, i, :, :, :].contiguous()
                group = group.view(batch_size, group_size, h, w)
                processed = self.band_extractors[i](group)
                processed_groups.append(processed)

            spectral_features = torch.cat(processed_groups, dim=1)
            output = x * base_attention + self.lambda_physical * spectral_features
        else:
            output = x * base_attention

        return output


class PhysicsConstrainedFeaturePyramid(nn.Module):
    """
    物理约束特征金字塔
    """

    def __init__(self, in_channels, pyramid_levels=3):
        super().__init__()

        self.in_channels = in_channels
        self.pyramid_levels = pyramid_levels


        self.downsample_convs = nn.ModuleList()

        for i in range(pyramid_levels - 1):
            self.downsample_convs.append(
                nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1)
            )


        self.physical_weight = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        batch_size, channels, h, w = x.shape


        pyramid_features = [x]
        current = x


        for down_conv in self.downsample_convs:
            current = down_conv(current)
            pyramid_features.append(current)


        consistency_loss = 0
        for i in range(1, len(pyramid_features)):
            upsampled = F.interpolate(
                pyramid_features[i],
                size=(h, w),
                mode='bilinear',
                align_corners=True
            )
            consistency_loss += F.mse_loss(upsampled, pyramid_features[0])


        fused_features = pyramid_features[0]
        for i in range(1, len(pyramid_features)):
            upsampled = F.interpolate(
                pyramid_features[i],
                size=(h, w),
                mode='bilinear',
                align_corners=True
            )
            fused_features = fused_features + upsampled

        fused_features = fused_features / len(pyramid_features)


        output = fused_features + self.physical_weight * consistency_loss * x

        return output, consistency_loss


class UncertaintyWeightedFusion(nn.Module):
    """
    不确定性加权融合
    """

    def __init__(self, in_channels, num_branches=3):
        super().__init__()

        self.in_channels = in_channels
        self.num_branches = num_branches


        self.uncertainty_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * num_branches, in_channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, 1, 1),
            nn.Softplus()
        )


        self.fusion_weights = nn.Sequential(
            nn.Conv2d(in_channels * num_branches, in_channels, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels, num_branches, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, branch_features):
        h, w = branch_features[0].shape[2:]
        aligned_features = []

        for feat in branch_features:
            if feat.shape[2:] != (h, w):
                feat = F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=True)
            aligned_features.append(feat)

        concat_features = torch.cat(aligned_features, dim=1)
        uncertainty = self.uncertainty_predictor(concat_features).squeeze()
        fusion_weights = self.fusion_weights(concat_features)

        fused = 0
        for i, feat in enumerate(aligned_features):
            fused += fusion_weights[:, i:i + 1, :, :] * feat

        return fused, uncertainty


class DynamicKernelSelection(nn.Module):
    """
    动态核选择
    """

    def __init__(self, in_channels, out_channels=None, kernel_sizes=[3, 5, 7]):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.kernel_sizes = kernel_sizes
        self.num_kernels = len(kernel_sizes)

        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, self.out_channels, k, padding=k // 2)
            for k in kernel_sizes
        ])

        self.kernel_selector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, self.num_kernels, 1),
        )

        self.tau = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        batch_size = x.size(0)
        selector_logits = self.kernel_selector(x)

        if self.training:
            selector_weights = F.gumbel_softmax(
                selector_logits.view(batch_size, -1),
                tau=self.tau,
                dim=1,
                hard=False
            )
            selector_weights = selector_weights.view(batch_size, self.num_kernels, 1, 1)
        else:
            selector_weights = F.softmax(selector_logits, dim=1)

        conv_outputs = []
        for conv in self.convs:
            conv_out = conv(x)
            conv_outputs.append(conv_out)

        output = torch.zeros_like(conv_outputs[0])
        for i in range(self.num_kernels):
            output = output + selector_weights[:, i:i + 1, :, :] * conv_outputs[i]

        selection_distribution = F.softmax(selector_logits.view(batch_size, -1), dim=-1)

        return output, selection_distribution


class PhysicsGuidedDistillationLoss(nn.Module):
    """
    物理引导的知识蒸馏损失
    """

    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha

    def forward(self, student_outputs, images, targets):

        red_intensity = images[:, 0, :, :].mean(dim=[1, 2])


        gray = 0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]
        grad_x = torch.abs(gray[:, 1:, :] - gray[:, :-1, :]).mean(dim=[1, 2])
        grad_y = torch.abs(gray[:, :, 1:] - gray[:, :, :-1]).mean(dim=[1, 2])
        texture_complexity = (grad_x + grad_y) / 2


        red_intensity = (red_intensity - red_intensity.mean()) / (red_intensity.std() + 1e-8)
        texture_complexity = (texture_complexity - texture_complexity.mean()) / (texture_complexity.std() + 1e-8)
        student_norm = (student_outputs - student_outputs.mean()) / (student_outputs.std() + 1e-8)


        red_correlation = (red_intensity * student_norm).mean()
        red_constraint = F.relu(red_correlation)

        texture_correlation = (texture_complexity * student_norm).mean()
        texture_constraint = F.relu(-texture_correlation)


        non_negativity = F.relu(-student_outputs).mean()

        total_loss = self.alpha * (red_constraint + texture_constraint) + 0.1 * non_negativity

        return total_loss, {
            'red_constraint': red_constraint.item(),
            'texture_constraint': texture_constraint.item(),
            'non_negativity': non_negativity.item()
        }


class InnovativeConvNeXtRegressor(nn.Module):
    """
    创新版 ConvNeXt 回归模型
    """

    def __init__(self, model_name='convnext_tiny', num_classes=1, pretrained=True):
        super().__init__()

        model_dict = {
            'convnext_tiny': models.convnext_tiny,
            'convnext_small': models.convnext_small,
            'convnext_base': models.convnext_base,
            'convnext_large': models.convnext_large,
        }

        if model_name not in model_dict:
            raise ValueError(f"Unsupported ConvNeXt variant: {model_name}")

        if pretrained:
            try:
                if model_name == 'convnext_tiny':
                    weights = models.ConvNeXt_Tiny_Weights.DEFAULT
                elif model_name == 'convnext_small':
                    weights = models.ConvNeXt_Small_Weights.DEFAULT
                elif model_name == 'convnext_base':
                    weights = models.ConvNeXt_Base_Weights.DEFAULT
                elif model_name == 'convnext_large':
                    weights = models.ConvNeXt_Large_Weights.DEFAULT

                self.backbone = model_dict[model_name](weights=weights)
                print(f"Loaded pretrained ConvNeXt weights: {model_name}")
            except Exception as e:
                print(f"Could not load pretrained ConvNeXt weights: {e}")
                print("Using randomly initialized ConvNeXt weights")
                self.backbone = model_dict[model_name](weights=None)
        else:
            self.backbone = model_dict[model_name](weights=None)
            print("Using randomly initialized ConvNeXt weights")

        feature_dims = {
            'convnext_tiny': 768,
            'convnext_small': 768,
            'convnext_base': 1024,
            'convnext_large': 1536
        }
        self.in_features = feature_dims.get(model_name, 768)

        print(f"ConvNeXt {model_name} feature dimension: {self.in_features}")

        self.backbone.classifier = nn.Identity()


        self.spectral_attention = SpectralAttentionModule(self.in_features)
        self.feature_pyramid = PhysicsConstrainedFeaturePyramid(self.in_features, pyramid_levels=3)

        self.branch1 = nn.Sequential(nn.Conv2d(self.in_features, self.in_features, 1), nn.GELU())
        self.branch2 = nn.Sequential(nn.Conv2d(self.in_features, self.in_features, 3, padding=1), nn.GELU())
        self.branch3 = nn.Sequential(nn.Conv2d(self.in_features, self.in_features, 5, padding=2), nn.GELU())

        self.uncertainty_fusion = UncertaintyWeightedFusion(self.in_features, num_branches=3)
        self.dynamic_kernel = DynamicKernelSelection(self.in_features, out_channels=self.in_features,
                                                     kernel_sizes=[3, 5, 7])
        self.distillation_loss = PhysicsGuidedDistillationLoss()

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.regression_head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(self.in_features),
            nn.Linear(self.in_features, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

        self.model_name = model_name
        print("FMC-ConvNeXt initialized with five task-oriented modules")

    def forward(self, x, return_features=False, return_uncertainty=False):
        """
        前向传播
        Args:
            x: 输入图像
            return_features: 是否返回特征
            return_uncertainty: 是否返回不确定性信息
        Returns:
            根据参数不同返回不同数量的值
        """
        features = self.backbone.features(x)
        features = self.spectral_attention(features)
        features, consistency_loss = self.feature_pyramid(features)

        branch1_out = self.branch1(features)
        branch2_out = self.branch2(features)
        branch3_out = self.branch3(features)

        fused_features, uncertainty = self.uncertainty_fusion([branch1_out, branch2_out, branch3_out])
        dynamic_features, kernel_dist = self.dynamic_kernel(fused_features)

        pooled = self.global_pool(dynamic_features)
        output = self.regression_head(pooled)

        if output.dim() > 1 and output.shape[-1] == 1:
            output = output.squeeze(-1)

        if return_features:
            if return_uncertainty:

                return output, pooled, uncertainty, kernel_dist, consistency_loss
            else:

                return output, pooled
        return output

    def extract_features(self, x):
        with torch.no_grad():
            features = self.backbone.features(x)
            features = self.spectral_attention(features)
            features, _ = self.feature_pyramid(features)

            branch1_out = self.branch1(features)
            branch2_out = self.branch2(features)
            branch3_out = self.branch3(features)

            fused_features, _ = self.uncertainty_fusion([branch1_out, branch2_out, branch3_out])
            dynamic_features, _ = self.dynamic_kernel(fused_features)

            pooled = self.global_pool(dynamic_features)
            features = torch.flatten(pooled, 1)

        return features


class InnovativeConvNeXt_T_Regressor(InnovativeConvNeXtRegressor):
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__(model_name='convnext_tiny', num_classes=num_classes, pretrained=pretrained)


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
        """估算模型FLOPs（简化版）。

        注意：thop.profile 会在各层 module 上临时注册 total_ops/total_params，
        某些版本会把它们残留在 state_dict 中，导致后续 load_state_dict(strict=True)
        出现 Unexpected key(s)。因此 profile 后必须清理这些字段。
        """
        try:
            from thop import profile
            flops, params = profile(self.model, inputs=(sample_input,), verbose=False)
            return flops
        except Exception:

            total_params = self.training_stats['model_params']['total_params']

            estimated_flops = total_params * 2 * 224 * 224
            return estimated_flops
        finally:

            remove_thop_counting_buffers(self.model)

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


        r2 = r2_score(all_targets_norm, all_preds_norm)
        mae = mean_absolute_error(all_targets_norm, all_preds_norm)
        rmse = np.sqrt(mean_squared_error(all_targets_norm, all_preds_norm))

        def calculate_mape(y_true, y_pred):
            y_true, y_pred = np.array(y_true), np.array(y_pred)
            mask = y_true != 0
            if np.any(mask):
                return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            return 0.0

        mape = calculate_mape(all_targets_norm, all_preds_norm)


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

            r2_original = r2_score(all_targets_original, all_preds_original)
            mae_original = mean_absolute_error(all_targets_original, all_preds_original)
            rmse_original = np.sqrt(mean_squared_error(all_targets_original, all_preds_original))
            mape_original = calculate_mape(all_targets_original, all_preds_original)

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
        """测量模型推理时间"""
        self.model.eval()


        sample_images = []
        for i, batch in enumerate(dataloader):
            images, _, _ = batch
            sample_images.append(images)
            if i >= 5:
                break
        if not sample_images:
            return {'avg_time_per_image_ms': 0, 'fps': 0}

        sample_images = torch.cat(sample_images, dim=0)[:32]
        batch_size = len(sample_images)


        for _ in range(num_warmup):
            with torch.no_grad():
                _ = self.model(sample_images.to(self.device))


        if torch.cuda.is_available():
            torch.cuda.synchronize()


        times = []
        for _ in range(num_iterations):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start_time = time.time()

            with torch.no_grad():
                _ = self.model(sample_images.to(self.device))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - start_time)

        total_time = np.sum(times)
        avg_time_per_batch = np.mean(times)
        std_time_per_batch = np.std(times)
        avg_time_per_image = total_time / (num_iterations * batch_size) if num_iterations * batch_size > 0 else 0
        fps = 1.0 / avg_time_per_image if avg_time_per_image > 0 else 0

        inference_metrics = {
            'avg_time_per_batch_ms': avg_time_per_batch * 1000,
            'std_time_per_batch_ms': std_time_per_batch * 1000,
            'avg_time_per_image_ms': avg_time_per_image * 1000,
            'fps': fps,
            'batch_size': batch_size,
            'total_iterations': num_iterations,
            'total_time': total_time
        }

        self.training_stats['inference_times'].append(inference_metrics)

        return inference_metrics

    def measure_edge_deployment_metrics(self, dataloader, num_warmup=20, num_iterations=100, use_amp=True):
        """
        Measure batch-size-one inference and memory characteristics.

        The returned metrics include latency, throughput, theoretical FP32/FP16
        parameter memory, and peak PyTorch CUDA allocation and reservation.
        """
        self.model.eval()
        memory_metrics = estimate_model_memory(self.model)


        sample = None
        for batch in dataloader:
            images = batch[0]
            if images is not None and len(images) > 0:
                sample = images[:1]
                break
        if sample is None:
            sample = torch.randn(1, 3, 224, 224)

        sample = sample.to(self.device, non_blocking=True)

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            baseline_allocated = torch.cuda.memory_allocated(self.device)
            baseline_reserved = torch.cuda.memory_reserved(self.device)
        else:
            baseline_allocated = None
            baseline_reserved = None

        # warm-up
        with torch.no_grad():
            for _ in range(num_warmup):
                with autocast(enabled=(cuda_available and use_amp)):
                    _ = self.model(sample)

        if cuda_available:
            torch.cuda.synchronize(self.device)

            torch.cuda.reset_peak_memory_stats(self.device)
            baseline_allocated = torch.cuda.memory_allocated(self.device)
            baseline_reserved = torch.cuda.memory_reserved(self.device)

        times = []
        with torch.no_grad():
            for _ in range(num_iterations):
                if cuda_available:
                    torch.cuda.synchronize(self.device)
                start = time.time()
                with autocast(enabled=(cuda_available and use_amp)):
                    _ = self.model(sample)
                if cuda_available:
                    torch.cuda.synchronize(self.device)
                times.append(time.time() - start)

        avg_time = float(np.mean(times)) if times else 0.0
        std_time = float(np.std(times)) if times else 0.0
        fps = float(1.0 / avg_time) if avg_time > 0 else 0.0

        if cuda_available:
            peak_allocated = torch.cuda.max_memory_allocated(self.device)
            peak_reserved = torch.cuda.max_memory_reserved(self.device)
            current_allocated = torch.cuda.memory_allocated(self.device)
            current_reserved = torch.cuda.memory_reserved(self.device)
        else:
            peak_allocated = peak_reserved = current_allocated = current_reserved = None

        edge_metrics = {
            "edge_batch_size": 1,
            "edge_use_amp": bool(cuda_available and use_amp),
            "edge_avg_inference_time_ms": avg_time * 1000,
            "edge_std_inference_time_ms": std_time * 1000,
            "edge_fps": fps,
            "edge_num_warmup": int(num_warmup),
            "edge_num_iterations": int(num_iterations),
            "param_memory_fp32_MB": memory_metrics["param_memory_fp32_MB"],
            "param_memory_fp16_MB": memory_metrics["param_memory_fp16_MB"],
            "model_memory_actual_MB": memory_metrics["model_memory_actual_MB"],
            "buffer_memory_actual_MB": memory_metrics["buffer_memory_actual_MB"],
            "cuda_available": bool(cuda_available),
            "cuda_baseline_allocated_MB": bytes_to_mb(baseline_allocated),
            "cuda_baseline_reserved_MB": bytes_to_mb(baseline_reserved),
            "peak_inference_vram_allocated_MB": bytes_to_mb(peak_allocated),
            "peak_inference_vram_allocated_GB": bytes_to_gb(peak_allocated),
            "peak_inference_vram_reserved_MB": bytes_to_mb(peak_reserved),
            "peak_inference_vram_reserved_GB": bytes_to_gb(peak_reserved),
            "extra_activation_peak_MB": bytes_to_mb(max(0, peak_allocated - baseline_allocated)) if cuda_available else None,
            "cuda_current_allocated_MB": bytes_to_mb(current_allocated),
            "cuda_current_reserved_MB": bytes_to_mb(current_reserved),
            "note": "Peak VRAM is measured with PyTorch CUDA memory stats under batch-size-one inference; Jetson FPS should be validated on-device."
        }

        self.training_stats['memory_metrics'] = edge_metrics
        return edge_metrics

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
            epoch_start = time.time()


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
            print(f"    ️ 未保存最佳模型，使用最终模型")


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


class TurbidityDataset(Dataset):
    def __init__(self, csv_path, img_dir, target_col="turbidity", train=True, domain_name="target"):
        self.df = pd.read_csv(csv_path)
        self.img_dir = Path(img_dir)
        self.target_col = target_col
        self.train = train
        self.domain_name = domain_name

        if target_col not in self.df.columns:
            print(f"警告: 列 '{target_col}' 在 {csv_path} 中不存在!")
            print(f"可用列: {self.df.columns.tolist()}")
            for col in self.df.columns:
                if 'turbidity' in col.lower() or '浊度' in col.lower():
                    target_col = col
                    print(f"自动选择列: {target_col}")
                    break
            else:
                numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    target_col = numeric_cols[0]
                    print(f"使用第一个数值列: {target_col}")
                else:
                    raise ValueError(f"在 {csv_path} 中没有找到数值列!")

        self.target_col = target_col
        self._match_files()

        if len(self.file_paths) == 0:
            print(f"警告: {domain_name} 没有匹配的图像文件!")
            return

        self.y = np.array(self.y, dtype=np.float32)
        self.augmentation = self._get_transforms()

        self.target_mean = float(np.mean(self.y))
        self.target_std = float(np.std(self.y))
        if self.target_std < 0.1:
            self.target_std = 1.0

        print(f"{domain_name}: {len(self)}个样本, {target_col}范围: [{self.y.min():.2f}, {self.y.max():.2f}]")
        print(f"标准化参数 - 均值: {self.target_mean:.4f}, 标准差: {self.target_std:.4f}")

    def _match_files(self):
        self.file_paths = []
        self.y = []
        self.filenames = []

        if not self.img_dir.exists():
            print(f"错误: 图像文件夹不存在: {self.img_dir}")
            return

        image_extensions = ['.bmp', '.BMP', '.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG']
        file_map = {}
        for ext in image_extensions:
            for file_path in self.img_dir.glob(f'*{ext}'):
                file_map[file_path.name.lower()] = file_path
                file_map[file_path.stem.lower()] = file_path

        matched_count = 0
        for idx, row in self.df.iterrows():
            csv_filename = str(row["filename"]).strip().lower()
            if csv_filename in file_map:
                self.file_paths.append(file_map[csv_filename])
                self.y.append(row[self.target_col])
                self.filenames.append(csv_filename)
                matched_count += 1
            else:
                basename = Path(csv_filename).stem.lower()
                if basename in file_map:
                    self.file_paths.append(file_map[basename])
                    self.y.append(row[self.target_col])
                    self.filenames.append(basename)
                    matched_count += 1

        print(f"  {self.domain_name}匹配成功: {matched_count}/{len(self.df)} 个样本")

    def _get_transforms(self):
        if self.train:
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        filename = self.filenames[idx]

        try:
            img = Image.open(img_path).convert("RGB")
            img = self.augmentation(img)
        except Exception as e:
            print(f"图像加载错误 {img_path}: {e}")
            img = torch.randn(3, 224, 224) * 0.1

        normalized_target = (self.y[idx] - self.target_mean) / self.target_std
        target_tensor = torch.tensor(normalized_target, dtype=torch.float32)

        return img, target_tensor, filename

    def denormalize(self, normalized_values):
        if isinstance(normalized_values, list):
            normalized_values = np.array(normalized_values)
        elif isinstance(normalized_values, torch.Tensor):
            normalized_values = normalized_values.cpu().numpy()

        if len(normalized_values) == 0:
            return np.array([])

        y_original = (normalized_values * self.target_std + self.target_mean).astype(float)
        y_original = np.maximum(y_original, 0.1)
        return y_original.tolist()


class TurbiditySubset(Subset):
    def __init__(self, dataset, indices):
        super().__init__(dataset, indices)
        self.dataset = dataset

    def denormalize(self, normalized_values):
        return self.dataset.denormalize(normalized_values)


TRANSFER_MODE = "all"
SAVE_SOURCE_MODEL_FILE = True


def set_seed(seed=42):
    """固定随机种子，保证划分和训练过程尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_stats_from_indices(dataset, indices):
    """只用训练子集计算标签标准化参数，避免验证/测试标签信息进入标准化统计。"""
    values = np.array(dataset.y, dtype=np.float32)[list(indices)]
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 0.1:
        std = 1.0
    return mean, std


def apply_norm_to_dataset(dataset, mean, std):
    """给一个 TurbidityDataset 设置指定的 mean/std。"""
    dataset.target_mean = float(mean)
    dataset.target_std = float(std if std >= 0.1 else 1.0)


def make_subset(dataset, indices):
    return TurbiditySubset(dataset, list(indices))


def make_loader(dataset, batch_size, shuffle, seed=42):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


SAMPLING_POINT_SEPARATORS = ("-", "_")


def extract_sampling_point_id(filename, separators=SAMPLING_POINT_SEPARATORS):
    """从图像文件名中提取采样点ID。

    支持的默认命名规则：
        <采样点ID>-<图像序号>.<扩展名>
        <采样点ID>_<图像序号>.<扩展名>

    例如 ``33-12.jpg`` 和 ``33_12.bmp`` 均提取为采样点 ``33``。
    为防止采样点泄漏，若文件名不符合任一规则则直接报错，
    而不是退化为图像级划分。

    参数
    ----
    filename:
        图像文件名或路径。
    separators:
        允许的分隔符。既可传入单个字符串，也可传入字符串序列。
    """
    stem = Path(str(filename)).stem.strip()

    if isinstance(separators, str):
        separators = (separators,)
    else:
        separators = tuple(separators)


    candidates = []
    for separator in separators:
        if not separator:
            continue
        position = stem.find(separator)
        if position > 0:
            candidates.append((position, separator))

    if not candidates:
        allowed = "、".join(repr(separator) for separator in separators)
        raise ValueError(
            f"文件名 '{filename}' 不包含有效的采样点分隔符（允许：{allowed}）。"
            "请确保命名格式为 '<采样点ID>-<图像序号>.<扩展名>' "
            "或 '<采样点ID>_<图像序号>.<扩展名>'。"
        )

    split_position, used_separator = min(candidates, key=lambda item: item[0])
    sampling_point_id = stem[:split_position].strip()
    frame_id = stem[split_position + len(used_separator):].strip()

    if not sampling_point_id:
        raise ValueError(f"无法从文件名 '{filename}' 提取采样点ID。")
    if not frame_id:
        raise ValueError(f"文件名 '{filename}' 缺少图像序号。")

    return sampling_point_id


def get_sampling_point_ids(dataset):
    """返回与dataset索引一一对应的采样点ID列表。"""
    if not hasattr(dataset, 'filenames'):
        raise AttributeError("dataset缺少filenames属性，无法执行采样点隔离划分。")
    return [extract_sampling_point_id(name) for name in dataset.filenames]


def build_sampling_point_index(dataset):
    """建立 sampling_point_id -> image indices 的映射。"""
    point_to_indices = {}
    for idx, point_id in enumerate(get_sampling_point_ids(dataset)):
        point_to_indices.setdefault(point_id, []).append(idx)
    return point_to_indices


def _natural_sampling_point_key(value):
    """用于打印采样点ID的自然排序。"""
    value = str(value)
    return (0, int(value)) if value.isdigit() else (1, value)


def assert_dataset_alignment(train_dataset, eval_dataset, domain_name):
    """确认train/eval两套transform的数据索引完全一致。"""
    if len(train_dataset) != len(eval_dataset):
        raise ValueError(
            f"{domain_name} 的train/eval数据长度不一致: "
            f"{len(train_dataset)} != {len(eval_dataset)}"
        )
    if list(train_dataset.filenames) != list(eval_dataset.filenames):
        raise ValueError(
            f"{domain_name} 的train/eval文件顺序不一致，不能安全复用采样点级索引。"
        )


def _indices_from_points(point_to_indices, selected_points):
    indices = []
    for point_id in selected_points:
        indices.extend(point_to_indices[point_id])
    return sorted(indices)


def split_train_val_by_sampling_point(dataset, val_ratio=0.2, seed=42):
    """按采样点划分train/val；同一采样点的图像不会跨子集。"""
    point_to_indices = build_sampling_point_index(dataset)
    points = sorted(point_to_indices.keys(), key=_natural_sampling_point_key)
    if len(points) < 2:
        raise ValueError(f"至少需要2个采样点才能划分train/val，当前仅有{len(points)}个。")

    rng = random.Random(seed)
    rng.shuffle(points)
    val_count = max(1, int(round(len(points) * val_ratio)))
    val_count = min(val_count, len(points) - 1)

    val_points = points[:val_count]
    train_points = points[val_count:]
    train_indices = _indices_from_points(point_to_indices, train_points)
    val_indices = _indices_from_points(point_to_indices, val_points)

    assert set(train_points).isdisjoint(val_points)
    return train_indices, val_indices, train_points, val_points


def split_train_val_test_by_sampling_point(dataset, test_ratio=0.2, val_ratio_in_dev=0.2, seed=42):
    """按采样点划分train/val/test；三个子集的采样点严格互斥。"""
    point_to_indices = build_sampling_point_index(dataset)
    points = sorted(point_to_indices.keys(), key=_natural_sampling_point_key)
    if len(points) < 3:
        raise ValueError(f"至少需要3个采样点才能划分train/val/test，当前仅有{len(points)}个。")

    rng = random.Random(seed)
    rng.shuffle(points)

    test_count = max(1, int(round(len(points) * test_ratio)))
    test_count = min(test_count, len(points) - 2)
    test_points = points[:test_count]
    dev_points = points[test_count:]

    rng_val = random.Random(seed + 100)
    rng_val.shuffle(dev_points)
    val_count = max(1, int(round(len(dev_points) * val_ratio_in_dev)))
    val_count = min(val_count, len(dev_points) - 1)
    val_points = dev_points[:val_count]
    train_points = dev_points[val_count:]

    train_set, val_set, test_set = set(train_points), set(val_points), set(test_points)
    if not train_set.isdisjoint(val_set):
        raise RuntimeError("train与val存在采样点重叠。")
    if not train_set.isdisjoint(test_set):
        raise RuntimeError("train与test存在采样点重叠。")
    if not val_set.isdisjoint(test_set):
        raise RuntimeError("val与test存在采样点重叠。")

    train_indices = _indices_from_points(point_to_indices, train_points)
    val_indices = _indices_from_points(point_to_indices, val_points)
    test_indices = _indices_from_points(point_to_indices, test_points)

    return train_indices, val_indices, test_indices, train_points, val_points, test_points


def print_sampling_point_split(domain_name, dataset, train_indices, val_indices, test_indices=None,
                               train_points=None, val_points=None, test_points=None):
    """打印并再次检查采样点隔离结果。"""
    point_ids = get_sampling_point_ids(dataset)

    def points_from_indices(indices):
        return {point_ids[i] for i in indices}

    train_set = points_from_indices(train_indices)
    val_set = points_from_indices(val_indices)
    test_set = points_from_indices(test_indices) if test_indices is not None else set()

    if not train_set.isdisjoint(val_set):
        raise RuntimeError(f"{domain_name}: train/val采样点发生泄漏。")
    if test_indices is not None:
        if not train_set.isdisjoint(test_set):
            raise RuntimeError(f"{domain_name}: train/test采样点发生泄漏。")
        if not val_set.isdisjoint(test_set):
            raise RuntimeError(f"{domain_name}: val/test采样点发生泄漏。")

    print(f"  {domain_name} 采样点隔离检查通过:")
    print(f"    Train: {len(train_set)} points / {len(train_indices)} images -> "
          f"{sorted(train_set, key=_natural_sampling_point_key)}")
    print(f"    Val:   {len(val_set)} points / {len(val_indices)} images -> "
          f"{sorted(val_set, key=_natural_sampling_point_key)}")
    if test_indices is not None:
        print(f"    Test:  {len(test_set)} points / {len(test_indices)} images -> "
              f"{sorted(test_set, key=_natural_sampling_point_key)}")
    print("     同一采样点的全部图像仅属于一个数据子集。")


def is_thop_counting_key(key):
    """判断 state_dict 中是否为 thop.profile 残留的统计字段。"""
    return (
        key == "total_ops"
        or key == "total_params"
        or key.endswith(".total_ops")
        or key.endswith(".total_params")
    )


def clean_state_dict_for_loading(state_dict):
    """清理 state_dict，移除 thop.profile 残留的 total_ops/total_params。"""
    cleaned = {k: v for k, v in state_dict.items() if not is_thop_counting_key(k)}
    removed = len(state_dict) - len(cleaned)
    if removed > 0:
        print(f"     已清理 thop 统计字段: {removed} 个 total_ops/total_params 键")
    return cleaned


def remove_thop_counting_buffers(model):
    """从模型各 module 中删除 thop.profile 可能残留的 total_ops/total_params buffer。"""
    for module in model.modules():
        for attr in ("total_ops", "total_params"):
            if hasattr(module, attr):
                try:
                    delattr(module, attr)
                except Exception:
                    pass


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


def run_source_pretrain_target_sampling_point_experiment(
        target_column="turbidity",
        source_epochs=SOURCE_MAX_EPOCHS,
        target_epochs=TARGET_MAX_EPOCHS,
        batch_size=8,
        source_test_ratio=0.2,
        source_val_ratio_in_dev=0.2,
        test_ratio=0.2,
        val_ratio_in_dev=0.2,
        source_early_stopping_patience=SOURCE_PATIENCE,
        target_early_stopping_patience=TARGET_PATIENCE,
        early_stopping_min_delta=1e-4,
        seed=42,
        save_checkpoints=True,
):
    """主函数：源域预训练 + 采样点隔离的目标域监督微调（采样点隔离，无K折）。"""
    set_seed(seed)

    print("=" * 100)
    print(" FMC-ConvNeXt 源域预训练 + 目标域监督微调实验（无K折）")
    print("=" * 100)
    print("实验定义:")
    print("  1) Source-domain pretraining: 源域train/val/test均按采样点隔离；")
    print("  2) Target-domain supervised fine-tuning: 每个目标域按采样点固定划分train/val/test；")
    print("  3) 目标域模型加载源域最佳权重初始化，不再从 ImageNet 直接训练目标域；")
    print("  4) 固定独立 test sampling points 不参与 early stopping，只用于最终评估；")
    print("  5) 去掉 K 折验证，保留五个模块、早停、完整指标和边缘部署指标；不自动生成训练曲线图片。")
    print("=" * 100)
    print(f"target_column: {target_column}")
    print(f"TRANSFER_MODE: {TRANSFER_MODE}")
    print(f"source_epochs: {source_epochs}, target_epochs: {target_epochs}")
    print(f"source_patience: {source_early_stopping_patience}, target_patience: {target_early_stopping_patience}")
    print(f"batch_size: {batch_size}")
    print(f"source_test_ratio: {source_test_ratio}, source_val_ratio_in_dev: {source_val_ratio_in_dev}")
    print(f"target_test_ratio: {test_ratio}, target_val_ratio_in_dev: {val_ratio_in_dev}")
    print(f"seed: {seed}")
    print("=" * 100)

    if torch.cuda.is_available():
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB")

    checkpoint_dir = None
    if save_checkpoints:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_dir = os.path.join(RESULT_DIR, "checkpoints", f"source_pretrain_target_sampling_point_{timestamp}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f" 训练历史JSON保存目录: {checkpoint_dir}")


    print("\n 检查数据文件...")
    for path, desc in [
        (SOURCE_CSV, "源域CSV"),
        (SOURCE_IMG_DIR, "源域图像文件夹"),
        (TARGET_CSV, "目标域1 CSV"),
        (TARGET_IMG_DIR, "目标域1 图像文件夹"),
        (TARGET2_CSV, "目标域2 CSV"),
        (TARGET2_IMG_DIR, "目标域2 图像文件夹"),
    ]:
        if os.path.exists(path):
            print(f"   {desc}: {path}")
        else:
            print(f"   {desc}不存在: {path}")
            return None


    print("\n 加载数据...")
    source_train_dataset = TurbidityDataset(SOURCE_CSV, SOURCE_IMG_DIR, target_col=target_column, train=True, domain_name="source_train_transform")
    source_eval_dataset = TurbidityDataset(SOURCE_CSV, SOURCE_IMG_DIR, target_col=target_column, train=False, domain_name="source_eval_transform")

    target1_train_dataset = TurbidityDataset(TARGET_CSV, TARGET_IMG_DIR, target_col=target_column, train=True, domain_name="target1_train_transform")
    target1_eval_dataset = TurbidityDataset(TARGET_CSV, TARGET_IMG_DIR, target_col=target_column, train=False, domain_name="target1_eval_transform")

    target2_train_dataset = TurbidityDataset(TARGET2_CSV, TARGET2_IMG_DIR, target_col=target_column, train=True, domain_name="target2_train_transform")
    target2_eval_dataset = TurbidityDataset(TARGET2_CSV, TARGET2_IMG_DIR, target_col=target_column, train=False, domain_name="target2_eval_transform")

    print("\n 样本数:")
    print(f"  source:  {len(source_train_dataset)}")
    print(f"  target1: {len(target1_train_dataset)}")
    print(f"  target2: {len(target2_train_dataset)}")


    source_result = train_source_pretrained_model(
        source_train_dataset=source_train_dataset,
        source_eval_dataset=source_eval_dataset,
        target_column=target_column,
        batch_size=batch_size,
        source_epochs=source_epochs,
        source_test_ratio=source_test_ratio,
        source_val_ratio_in_dev=source_val_ratio_in_dev,
        early_stopping_patience=source_early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        seed=seed,
        checkpoint_dir=checkpoint_dir,
    )


    target_results = {}
    for domain_name, train_ds, eval_ds in [
        ('target1', target1_train_dataset, target1_eval_dataset),
        ('target2', target2_train_dataset, target2_eval_dataset),
    ]:
        target_results[domain_name] = run_one_target_supervised_sampling_point_isolated(
            domain_name=domain_name,
            target_train_dataset=train_ds,
            target_eval_dataset=eval_ds,
            source_eval_dataset=source_eval_dataset,
            source_state_dict=source_result['state_dict'],
            batch_size=batch_size,
            test_ratio=test_ratio,
            val_ratio_in_dev=val_ratio_in_dev,
            target_epochs=target_epochs,
            early_stopping_patience=target_early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            seed=seed,
            checkpoint_dir=checkpoint_dir,
        )

    all_results = {
        'experiment_name': 'source_pretrain_target_supervised_finetuning_no_kfold',
        'experiment_definition': {
            'cn': '源域预训练 + 采样点隔离的目标域监督微调（采样点隔离，无K折）',
            'en': 'Source-pretrained supervised target-domain fine-tuning with sampling-point isolation validation',
            'note': 'This is a supervised transfer-learning experiment with strict sampling-point isolation; it is not zero-shot or few-shot.',
        },
        'config': {
            'target_column': target_column,
            'source_epochs': source_epochs,
            'target_epochs': target_epochs,
            'batch_size': batch_size,
            'source_test_ratio': source_test_ratio,
            'source_val_ratio_in_dev': source_val_ratio_in_dev,
            'target_test_ratio': test_ratio,
            'val_ratio_in_dev': val_ratio_in_dev,
            'source_early_stopping_patience': source_early_stopping_patience,
            'target_early_stopping_patience': target_early_stopping_patience,
            'early_stopping_min_delta': early_stopping_min_delta,
            'seed': seed,
            'transfer_mode': TRANSFER_MODE,
            'generate_figures': GENERATE_FIGURES,
            'split_unit': 'sampling_point',
            'sampling_point_separators': list(SAMPLING_POINT_SEPARATORS),
            'source_csv': SOURCE_CSV,
            'source_img_dir': SOURCE_IMG_DIR,
            'target1_csv': TARGET_CSV,
            'target1_img_dir': TARGET_IMG_DIR,
            'target2_csv': TARGET2_CSV,
            'target2_img_dir': TARGET2_IMG_DIR,
        },
        'source_result': source_result,
        'target_results': target_results,
    }

    saved_paths = save_source_pretrain_target_sampling_point_results(
        all_results,
        target_column=target_column,
        patience=target_early_stopping_patience,
    )
    all_results['saved_paths'] = saved_paths
    return all_results


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Train FMC-ConvNeXt with source-domain pretraining and "
            "sampling-point-isolated supervised target-domain adaptation."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=f"JSON path configuration (example: {DEFAULT_PATH_CONFIG})",
    )
    parser.add_argument("--source-csv", type=Path)
    parser.add_argument("--source-img-dir", type=Path)
    parser.add_argument("--target1-csv", type=Path)
    parser.add_argument("--target1-img-dir", type=Path)
    parser.add_argument("--target2-csv", type=Path)
    parser.add_argument("--target2-img-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(RESULT_DIR))
    parser.add_argument("--target-column", default="turbidity")
    parser.add_argument("--source-epochs", type=int, default=SOURCE_MAX_EPOCHS)
    parser.add_argument("--target-epochs", type=int, default=TARGET_MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--source-test-ratio", type=float, default=0.2)
    parser.add_argument("--source-val-ratio-in-dev", type=float, default=0.2)
    parser.add_argument("--target-test-ratio", type=float, default=0.2)
    parser.add_argument("--target-val-ratio-in-dev", type=float, default=0.2)
    parser.add_argument("--source-patience", type=int, default=SOURCE_PATIENCE)
    parser.add_argument("--target-patience", type=int, default=TARGET_PATIENCE)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--transfer-mode",
        choices=("all", "all_without_head"),
        default=TRANSFER_MODE,
    )
    parser.add_argument("--no-save-source-model", action="store_true")
    parser.add_argument("--no-save-checkpoints", action="store_true")
    return parser


def load_path_configuration(config_path):
    if config_path is None:
        return {}
    if not config_path.exists():
        raise FileNotFoundError(
            f"Path configuration not found: {config_path}. "
            "Provide --config or all six data-path arguments."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("The path configuration must contain a JSON object.")
    return data


def configure_runtime(args):
    global SOURCE_CSV, SOURCE_IMG_DIR, TARGET_CSV, TARGET_IMG_DIR
    global TARGET2_CSV, TARGET2_IMG_DIR, RESULT_DIR, TRANSFER_MODE
    global SAVE_SOURCE_MODEL_FILE

    config = load_path_configuration(args.config)
    values = {
        "source_csv": args.source_csv or config.get("source_csv"),
        "source_img_dir": args.source_img_dir or config.get("source_img_dir"),
        "target1_csv": args.target1_csv or config.get("target1_csv"),
        "target1_img_dir": args.target1_img_dir or config.get("target1_img_dir"),
        "target2_csv": args.target2_csv or config.get("target2_csv"),
        "target2_img_dir": args.target2_img_dir or config.get("target2_img_dir"),
    }
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(f"Missing required data paths: {', '.join(missing)}")

    SOURCE_CSV = str(values["source_csv"])
    SOURCE_IMG_DIR = str(values["source_img_dir"])
    TARGET_CSV = str(values["target1_csv"])
    TARGET_IMG_DIR = str(values["target1_img_dir"])
    TARGET2_CSV = str(values["target2_csv"])
    TARGET2_IMG_DIR = str(values["target2_img_dir"])
    RESULT_DIR = str(args.output_dir)
    TRANSFER_MODE = args.transfer_mode
    SAVE_SOURCE_MODEL_FILE = not args.no_save_source_model
    ensure_output_directories()


def main():
    args = build_argument_parser().parse_args()
    configure_runtime(args)

    print("=" * 100)
    print("FMC-ConvNeXt source pretraining and supervised target-domain adaptation")
    print("=" * 100)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {DEVICE}")
    print("=" * 100)

    start_time = time.time()
    try:
        run_source_pretrain_target_sampling_point_experiment(
            target_column=args.target_column,
            source_epochs=args.source_epochs,
            target_epochs=args.target_epochs,
            batch_size=args.batch_size,
            source_test_ratio=args.source_test_ratio,
            source_val_ratio_in_dev=args.source_val_ratio_in_dev,
            test_ratio=args.target_test_ratio,
            val_ratio_in_dev=args.target_val_ratio_in_dev,
            source_early_stopping_patience=args.source_patience,
            target_early_stopping_patience=args.target_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            seed=args.seed,
            save_checkpoints=not args.no_save_checkpoints,
        )
        elapsed = time.time() - start_time
        print(f"Experiment completed in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    except Exception as exc:
        print(f"Experiment failed: {exc}")
        import traceback

        traceback.print_exc()
        raise
    finally:
        cleanup_resources()
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
