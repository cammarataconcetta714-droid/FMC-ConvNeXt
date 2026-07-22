"""Sampling-point identification and leakage-safe dataset splitting."""

import random
from pathlib import Path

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


def assert_sampling_point_isolation(dataset, train_indices, val_indices, test_indices=None):
    """Raise if any sampling point appears in more than one subset."""
    point_ids = get_sampling_point_ids(dataset)

    def selected_points(indices):
        return {point_ids[index] for index in indices}

    train_points = selected_points(train_indices)
    val_points = selected_points(val_indices)
    test_points = selected_points(test_indices) if test_indices is not None else set()
    if not train_points.isdisjoint(val_points):
        raise RuntimeError("train and validation contain overlapping sampling points.")
    if test_indices is not None and not train_points.isdisjoint(test_points):
        raise RuntimeError("train and test contain overlapping sampling points.")
    if test_indices is not None and not val_points.isdisjoint(test_points):
        raise RuntimeError("validation and test contain overlapping sampling points.")
    return True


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

    train_indices = _indices_from_points(point_to_indices, train_points)
    val_indices = _indices_from_points(point_to_indices, val_points)
    test_indices = _indices_from_points(point_to_indices, test_points)

    assert_sampling_point_isolation(dataset, train_indices, val_indices, test_indices)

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

    assert_sampling_point_isolation(dataset, train_indices, val_indices, test_indices)

    print(f"  {domain_name} 采样点隔离检查通过:")
    print(f"    Train: {len(train_set)} points / {len(train_indices)} images -> "
          f"{sorted(train_set, key=_natural_sampling_point_key)}")
    print(f"    Val:   {len(val_set)} points / {len(val_indices)} images -> "
          f"{sorted(val_set, key=_natural_sampling_point_key)}")
    if test_indices is not None:
        print(f"    Test:  {len(test_set)} points / {len(test_indices)} images -> "
              f"{sorted(test_set, key=_natural_sampling_point_key)}")
    print("     同一采样点的全部图像仅属于一个数据子集。")
