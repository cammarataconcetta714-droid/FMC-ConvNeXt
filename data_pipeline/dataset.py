"""Dataset loading, image preprocessing, and target normalization."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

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
