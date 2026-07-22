"""FMC-ConvNeXt regression model."""

import torch
import torch.nn as nn
from torchvision import models

from .modules import (
    DynamicKernelSelection,
    PhysicsConstrainedFeaturePyramid,
    PhysicsGuidedDistillationLoss,
    SpectralAttentionModule,
    UncertaintyWeightedFusion,
)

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
