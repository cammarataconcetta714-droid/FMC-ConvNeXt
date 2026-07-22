"""Default, portable experiment settings for FMC-ConvNeXt."""

from pathlib import Path


DEFAULT_PATH_CONFIG = Path("configs/paths.example.json")

SOURCE_CSV = Path("data/source/source.csv")
SOURCE_IMG_DIR = Path("data/source/images")
TARGET1_CSV = Path("data/target1/target1.csv")
TARGET1_IMG_DIR = Path("data/target1/images")
TARGET2_CSV = Path("data/target2/target2.csv")
TARGET2_IMG_DIR = Path("data/target2/images")

SOURCE_MAX_EPOCHS = 60
SOURCE_PATIENCE = 15
TARGET_MAX_EPOCHS = 40
TARGET_PATIENCE = 8
BATCH_SIZE = 8
SEED = 42

SOURCE_TEST_RATIO = 0.2
SOURCE_VAL_RATIO_IN_DEV = 0.2
TARGET_TEST_RATIO = 0.2
TARGET_VAL_RATIO_IN_DEV = 0.2
EARLY_STOPPING_MIN_DELTA = 1e-4

TRANSFER_MODE = "all"
SAVE_SOURCE_MODEL_FILE = True
GENERATE_FIGURES = False
RESULT_DIR = Path("outputs/source_pretrain_target_sampling_point_isolated_edge_metrics")
SAMPLING_POINT_SEPARATORS = ("-", "_")
