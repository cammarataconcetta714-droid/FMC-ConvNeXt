"""Evaluation-only entry point for trained FMC-ConvNeXt weights."""

import argparse
import json
from pathlib import Path


def build_argument_parser():
    parser = argparse.ArgumentParser(description="Evaluate FMC-ConvNeXt without training or model selection.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--img-dir", type=Path, required=True)
    parser.add_argument("--target-column", default="turbidity")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--val-ratio-in-dev", type=float, default=0.2)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--deployment-metrics", action="store_true")
    return parser


def main():
    args = build_argument_parser().parse_args()

    import torch

    from data_pipeline.dataset import (
        TurbidityDataset,
        apply_norm_to_dataset,
        compute_stats_from_indices,
        make_loader,
        make_subset,
    )
    from data_pipeline.sampling_point_split import (
        print_sampling_point_split,
        split_train_val_test_by_sampling_point,
    )
    from engine.trainer import InnovativeConvNeXtTrainer
    from models.fmc_convnext import InnovativeConvNeXt_T_Regressor
    from utils.deployment import clean_state_dict_for_loading
    from utils.metrics import aggregate_by_sampling_point
    from utils.runtime import save_json, set_seed, to_json_compatible

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = TurbidityDataset(
        args.csv, args.img_dir, args.target_column, train=True, domain_name="evaluation_train_transform"
    )
    eval_dataset = TurbidityDataset(
        args.csv, args.img_dir, args.target_column, train=False, domain_name="evaluation_transform"
    )
    train_idx, val_idx, test_idx, train_points, val_points, test_points = (
        split_train_val_test_by_sampling_point(
            train_dataset,
            test_ratio=args.test_ratio,
            val_ratio_in_dev=args.val_ratio_in_dev,
            seed=args.seed,
        )
    )
    print_sampling_point_split(
        "evaluation",
        train_dataset,
        train_idx,
        val_idx,
        test_idx,
        train_points,
        val_points,
        test_points,
    )

    target_mean, target_std = compute_stats_from_indices(train_dataset, train_idx)
    apply_norm_to_dataset(train_dataset, target_mean, target_std)
    apply_norm_to_dataset(eval_dataset, target_mean, target_std)
    test_subset = make_subset(eval_dataset, test_idx)
    test_loader = make_loader(test_subset, args.batch_size, shuffle=False)

    model = InnovativeConvNeXt_T_Regressor(pretrained=False).to(device)
    checkpoint = torch.load(args.weights, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    model.load_state_dict(clean_state_dict_for_loading(checkpoint), strict=True)

    trainer = InnovativeConvNeXtTrainer(model, device, model_name="FMC-ConvNeXt evaluation")
    metrics = trainer.evaluate(test_loader, dataset=eval_dataset)
    filenames = [eval_dataset.filenames[index] for index in test_idx]
    point_results = aggregate_by_sampling_point(
        filenames, metrics["targets_original"], metrics["predictions_original"]
    )
    output = {
        "weights": str(args.weights),
        "test_sampling_points": list(test_points),
        "image_level_metrics": {
            "r2": metrics["r2_original"],
            "mae": metrics["mae_original"],
            "rmse": metrics["rmse_original"],
            "mape": metrics["mape_original"],
        },
        "sampling_point_level": point_results,
        "normalization": {"training_mean": target_mean, "training_std": target_std},
    }
    if args.deployment_metrics:
        output["deployment_metrics"] = trainer.measure_edge_deployment_metrics(test_loader)
    print(json.dumps(to_json_compatible(output), ensure_ascii=False, indent=2))
    if args.output_json:
        save_json(args.output_json, output)


if __name__ == "__main__":
    main()
