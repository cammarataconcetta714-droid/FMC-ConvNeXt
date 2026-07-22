"""The five FMC modules used by FMC-ConvNeXt."""

import torch
import torch.nn as nn
import torch.nn.functional as F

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
