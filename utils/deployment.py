"""Model size, FLOPs, latency, throughput, and memory utilities."""

import time

import numpy as np
import torch
from torch.cuda.amp import autocast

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


def get_cuda_memory_snapshot(device=None):
    """返回当前 PyTorch CUDA 显存快照。无 CUDA 时返回 None。"""
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "allocated_MB": None,
            "reserved_MB": None,
            "max_allocated_MB": None,
            "max_reserved_MB": None,
        }
    device = device or torch.device("cuda")
    torch.cuda.synchronize(device)
    return {
        "cuda_available": True,
        "allocated_MB": bytes_to_mb(torch.cuda.memory_allocated(device)),
        "reserved_MB": bytes_to_mb(torch.cuda.memory_reserved(device)),
        "max_allocated_MB": bytes_to_mb(torch.cuda.max_memory_allocated(device)),
        "max_reserved_MB": bytes_to_mb(torch.cuda.max_memory_reserved(device)),
    }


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


def estimate_flops(model, sample_input):
    """Estimate FLOPs while removing temporary THOP counting buffers."""
    try:
        from thop import profile

        flops, _ = profile(model, inputs=(sample_input,), verbose=False)
        return flops
    except Exception:
        total_params = sum(parameter.numel() for parameter in model.parameters())
        return total_params * 2 * 224 * 224
    finally:
        remove_thop_counting_buffers(model)


def measure_inference_time(model, dataloader, device, num_warmup=10, num_iterations=100):
    """Measure batched inference latency and throughput."""
    model.eval()
    sample_images = []
    for index, batch in enumerate(dataloader):
        images, _, _ = batch
        sample_images.append(images)
        if index >= 5:
            break
    if not sample_images:
        return {"avg_time_per_image_ms": 0, "fps": 0}

    sample_images = torch.cat(sample_images, dim=0)[:32]
    batch_size = len(sample_images)
    for _ in range(num_warmup):
        with torch.no_grad():
            model(sample_images.to(device))
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(num_iterations):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.time()
        with torch.no_grad():
            model(sample_images.to(device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time() - start_time)

    total_time = np.sum(times)
    avg_time_per_batch = np.mean(times)
    std_time_per_batch = np.std(times)
    denominator = num_iterations * batch_size
    avg_time_per_image = total_time / denominator if denominator > 0 else 0
    fps = 1.0 / avg_time_per_image if avg_time_per_image > 0 else 0
    return {
        "avg_time_per_batch_ms": avg_time_per_batch * 1000,
        "std_time_per_batch_ms": std_time_per_batch * 1000,
        "avg_time_per_image_ms": avg_time_per_image * 1000,
        "fps": fps,
        "batch_size": batch_size,
        "total_iterations": num_iterations,
        "total_time": total_time,
    }


def measure_edge_deployment_metrics(
    model, dataloader, device, num_warmup=20, num_iterations=100, use_amp=True
):
    """Measure batch-size-one latency, FPS, model memory, and peak VRAM."""
    model.eval()
    memory_metrics = estimate_model_memory(model)
    sample = None
    for batch in dataloader:
        images = batch[0]
        if images is not None and len(images) > 0:
            sample = images[:1]
            break
    if sample is None:
        sample = torch.randn(1, 3, 224, 224)
    sample = sample.to(device, non_blocking=True)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)
    else:
        baseline_allocated = baseline_reserved = None

    with torch.no_grad():
        for _ in range(num_warmup):
            with autocast(enabled=(cuda_available and use_amp)):
                model(sample)
    if cuda_available:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline_allocated = torch.cuda.memory_allocated(device)
        baseline_reserved = torch.cuda.memory_reserved(device)

    times = []
    with torch.no_grad():
        for _ in range(num_iterations):
            if cuda_available:
                torch.cuda.synchronize(device)
            start = time.time()
            with autocast(enabled=(cuda_available and use_amp)):
                model(sample)
            if cuda_available:
                torch.cuda.synchronize(device)
            times.append(time.time() - start)

    avg_time = float(np.mean(times)) if times else 0.0
    std_time = float(np.std(times)) if times else 0.0
    fps = float(1.0 / avg_time) if avg_time > 0 else 0.0
    if cuda_available:
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        current_allocated = torch.cuda.memory_allocated(device)
        current_reserved = torch.cuda.memory_reserved(device)
    else:
        peak_allocated = peak_reserved = current_allocated = current_reserved = None

    return {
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
        "extra_activation_peak_MB": (
            bytes_to_mb(max(0, peak_allocated - baseline_allocated)) if cuda_available else None
        ),
        "cuda_current_allocated_MB": bytes_to_mb(current_allocated),
        "cuda_current_reserved_MB": bytes_to_mb(current_reserved),
        "note": (
            "Peak VRAM is measured with PyTorch CUDA memory stats under batch-size-one "
            "inference; Jetson FPS should be validated on-device."
        ),
    }
