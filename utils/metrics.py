"""Regression metrics at image and sampling-point levels."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_pipeline.sampling_point_split import extract_sampling_point_id


def calculate_mape(y_true, y_pred):
    """Return MAPE (%) using the original non-zero-target convention."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if np.any(mask):
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return 0.0


def calculate_regression_metrics(y_true, y_pred):
    """Calculate R², MAE, RMSE, and MAPE without changing definitions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": calculate_mape(y_true, y_pred),
    }


def calculate_image_level_metrics(y_true, y_pred):
    """Explicit image-level entry point using the same metric definitions."""
    return calculate_regression_metrics(y_true, y_pred)


def aggregate_by_sampling_point(filenames, targets, predictions):
    """Average image predictions and targets within each sampling point."""
    grouped_targets = defaultdict(list)
    grouped_predictions = defaultdict(list)
    for filename, target, prediction in zip(filenames, targets, predictions):
        point_id = extract_sampling_point_id(filename)
        grouped_targets[point_id].append(float(target))
        grouped_predictions[point_id].append(float(prediction))

    point_ids = sorted(grouped_targets)
    point_targets = np.asarray([np.mean(grouped_targets[p]) for p in point_ids])
    point_predictions = np.asarray([np.mean(grouped_predictions[p]) for p in point_ids])
    return {
        "sampling_point_ids": point_ids,
        "targets": point_targets,
        "predictions": point_predictions,
        "metrics": calculate_regression_metrics(point_targets, point_predictions),
    }
