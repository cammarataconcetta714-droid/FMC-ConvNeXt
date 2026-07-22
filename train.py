"""Command-line entry point for FMC-ConvNeXt training and adaptation."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from configs.default_config import (
    BATCH_SIZE,
    DEFAULT_PATH_CONFIG,
    EARLY_STOPPING_MIN_DELTA,
    RESULT_DIR,
    SEED,
    SOURCE_MAX_EPOCHS,
    SOURCE_PATIENCE,
    SOURCE_TEST_RATIO,
    SOURCE_VAL_RATIO_IN_DEV,
    TARGET_MAX_EPOCHS,
    TARGET_PATIENCE,
    TARGET_TEST_RATIO,
    TARGET_VAL_RATIO_IN_DEV,
    TRANSFER_MODE,
)


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Train FMC-ConvNeXt with source-domain pretraining and "
            "sampling-point-isolated supervised target-domain adaptation."
        )
    )
    parser.add_argument("--config", type=Path, help=f"JSON path configuration (example: {DEFAULT_PATH_CONFIG})")
    parser.add_argument("--source-csv", type=Path)
    parser.add_argument("--source-img-dir", type=Path)
    parser.add_argument("--target1-csv", type=Path)
    parser.add_argument("--target1-img-dir", type=Path)
    parser.add_argument("--target2-csv", type=Path)
    parser.add_argument("--target2-img-dir", type=Path)
    parser.add_argument(
        "--result-dir",
        "--output-dir",
        dest="result_dir",
        type=Path,
        default=RESULT_DIR,
        help="Directory for models, checkpoints, and result summaries.",
    )
    parser.add_argument("--target-column", default="turbidity")
    parser.add_argument("--source-epochs", type=int, default=SOURCE_MAX_EPOCHS)
    parser.add_argument("--target-epochs", type=int, default=TARGET_MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--source-test-ratio", type=float, default=SOURCE_TEST_RATIO)
    parser.add_argument("--source-val-ratio-in-dev", type=float, default=SOURCE_VAL_RATIO_IN_DEV)
    parser.add_argument("--target-test-ratio", type=float, default=TARGET_TEST_RATIO)
    parser.add_argument("--target-val-ratio-in-dev", type=float, default=TARGET_VAL_RATIO_IN_DEV)
    parser.add_argument("--source-patience", type=int, default=SOURCE_PATIENCE)
    parser.add_argument("--target-patience", type=int, default=TARGET_PATIENCE)
    parser.add_argument("--early-stopping-min-delta", type=float, default=EARLY_STOPPING_MIN_DELTA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--transfer-mode", choices=("all", "all_without_head"), default=TRANSFER_MODE)
    parser.add_argument("--no-save-source-model", action="store_true")
    parser.add_argument("--no-save-checkpoints", action="store_true")
    return parser


def load_path_configuration(config_path):
    if config_path is None:
        return {}
    if not config_path.exists():
        raise FileNotFoundError(f"Path configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("The path configuration must contain a JSON object.")
    return data


def resolve_data_paths(args):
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
        raise ValueError(
            f"Missing required data paths: {', '.join(missing)}. "
            "Provide --config or all six path arguments."
        )
    return {name: str(value) for name, value in values.items()}


def run_experiment(args, paths):
    import torch

    from data_pipeline.dataset import TurbidityDataset
    from data_pipeline.sampling_point_split import SAMPLING_POINT_SEPARATORS
    from engine.trainer import (
        configure_engine,
        run_one_target_supervised_sampling_point_isolated,
        save_source_pretrain_target_sampling_point_results,
        train_source_pretrained_model,
    )
    from utils.runtime import ensure_output_directories, set_seed

    set_seed(args.seed)
    ensure_output_directories(args.result_dir)
    configure_engine(
        args.result_dir,
        transfer_mode=args.transfer_mode,
        save_source_model_file=not args.no_save_source_model,
    )

    for path_name, path_value in paths.items():
        if not os.path.exists(path_value):
            raise FileNotFoundError(f"Required data path does not exist ({path_name}): {path_value}")

    print("=" * 100)
    print("FMC-ConvNeXt source pretraining and supervised target-domain adaptation")
    print("Sampling points are isolated across train, validation, and test subsets.")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("=" * 100)

    source_train_dataset = TurbidityDataset(
        paths["source_csv"], paths["source_img_dir"], args.target_column, train=True,
        domain_name="source_train_transform"
    )
    source_eval_dataset = TurbidityDataset(
        paths["source_csv"], paths["source_img_dir"], args.target_column, train=False,
        domain_name="source_eval_transform"
    )
    target1_train_dataset = TurbidityDataset(
        paths["target1_csv"], paths["target1_img_dir"], args.target_column, train=True,
        domain_name="target1_train_transform"
    )
    target1_eval_dataset = TurbidityDataset(
        paths["target1_csv"], paths["target1_img_dir"], args.target_column, train=False,
        domain_name="target1_eval_transform"
    )
    target2_train_dataset = TurbidityDataset(
        paths["target2_csv"], paths["target2_img_dir"], args.target_column, train=True,
        domain_name="target2_train_transform"
    )
    target2_eval_dataset = TurbidityDataset(
        paths["target2_csv"], paths["target2_img_dir"], args.target_column, train=False,
        domain_name="target2_eval_transform"
    )

    checkpoint_dir = None
    if not args.no_save_checkpoints:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_dir = str(args.result_dir / "checkpoints" / f"experiment_{timestamp}")
        os.makedirs(checkpoint_dir, exist_ok=True)

    source_result = train_source_pretrained_model(
        source_train_dataset=source_train_dataset,
        source_eval_dataset=source_eval_dataset,
        target_column=args.target_column,
        batch_size=args.batch_size,
        source_epochs=args.source_epochs,
        source_test_ratio=args.source_test_ratio,
        source_val_ratio_in_dev=args.source_val_ratio_in_dev,
        early_stopping_patience=args.source_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        seed=args.seed,
        checkpoint_dir=checkpoint_dir,
    )

    target_results = {}
    for domain_name, train_dataset, eval_dataset in (
        ("target1", target1_train_dataset, target1_eval_dataset),
        ("target2", target2_train_dataset, target2_eval_dataset),
    ):
        target_results[domain_name] = run_one_target_supervised_sampling_point_isolated(
            domain_name=domain_name,
            target_train_dataset=train_dataset,
            target_eval_dataset=eval_dataset,
            source_eval_dataset=source_eval_dataset,
            source_state_dict=source_result["state_dict"],
            batch_size=args.batch_size,
            test_ratio=args.target_test_ratio,
            val_ratio_in_dev=args.target_val_ratio_in_dev,
            target_epochs=args.target_epochs,
            early_stopping_patience=args.target_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            seed=args.seed,
            checkpoint_dir=checkpoint_dir,
        )

    all_results = {
        "experiment_name": "source_pretrain_target_supervised_finetuning_no_kfold",
        "experiment_definition": {
            "en": "Source-pretrained supervised target-domain fine-tuning with sampling-point isolation validation",
            "note": "This is supervised transfer learning, not zero-shot or few-shot transfer.",
        },
        "config": {
            "target_column": args.target_column,
            "source_epochs": args.source_epochs,
            "target_epochs": args.target_epochs,
            "batch_size": args.batch_size,
            "source_test_ratio": args.source_test_ratio,
            "source_val_ratio_in_dev": args.source_val_ratio_in_dev,
            "target_test_ratio": args.target_test_ratio,
            "target_val_ratio_in_dev": args.target_val_ratio_in_dev,
            "source_early_stopping_patience": args.source_patience,
            "target_early_stopping_patience": args.target_patience,
            "early_stopping_min_delta": args.early_stopping_min_delta,
            "seed": args.seed,
            "transfer_mode": args.transfer_mode,
            "split_unit": "sampling_point",
            "sampling_point_separators": list(SAMPLING_POINT_SEPARATORS),
            **paths,
        },
        "source_result": source_result,
        "target_results": target_results,
    }
    saved_paths = save_source_pretrain_target_sampling_point_results(
        all_results, target_column=args.target_column, patience=args.target_patience
    )
    all_results["saved_paths"] = saved_paths
    return all_results


def main():
    args = build_argument_parser().parse_args()
    paths = resolve_data_paths(args)
    start_time = time.time()
    try:
        run_experiment(args, paths)
        elapsed = time.time() - start_time
        print(f"Experiment completed in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    finally:
        try:
            from utils.runtime import cleanup_resources

            cleanup_resources()
        except ImportError:
            pass


if __name__ == "__main__":
    main()
