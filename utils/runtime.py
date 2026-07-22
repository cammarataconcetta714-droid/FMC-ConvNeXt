"""Runtime, reproducibility, and serialization helpers."""

import json
import os
import random
from pathlib import Path

import numpy as np
import psutil
import torch


def ensure_output_directories(result_dir):
    """Create the standard result subdirectories."""
    result_dir = Path(result_dir)
    for directory in ("models", "results", "checkpoints"):
        (result_dir / directory).mkdir(parents=True, exist_ok=True)


def to_json_compatible(value):
    """Recursively convert common scientific Python values for JSON output."""
    if isinstance(value, dict):
        return {str(key): to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, payload):
    """Save a payload as UTF-8, human-readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_json_compatible(payload), handle, ensure_ascii=False, indent=2)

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
