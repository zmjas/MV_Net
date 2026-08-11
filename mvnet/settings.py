"""Fixed MV-Net paper settings.

These values are part of the implementation rather than experiment YAML.
Only paths and training runtime controls remain configurable.
"""

NUM_FOLDS = 3

# Data settings
DATA_FORMAT = "nii"
MODALITIES = ("flair", "t1", "t1ce", "t2")
FILE_SUFFIXES = ("flair", "t1", "t1ce", "t2")
LABEL_SUFFIX = "seg"
CROP_SIZE = (128, 128, 128)
NUM_WORKERS = 4
NORMALIZE = "zscore_nonzero"
PIN_MEMORY = True

# Model settings
IN_CHANNELS = 4
NUM_CLASSES = 4
BASE_CHANNELS = 16
TOKEN_GRID = (8, 8, 8)
TOKEN_HEADS = 4
SEQUENCE_DEPTH = 24
SEMANTIC_DIM = 64
RELATION_GRID = (8, 8, 8)
MAMBA_BACKEND = "mamba"
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2
DROPOUT = 0.1

# Loss settings
LAMBDA_CTX = 0.1
LAMBDA_SCL = 0.1
LAMBDA_RECT = 0.35
RECT_THRESHOLD = 0.85
RECT_WEIGHT = 2.0
INCLUDE_BACKGROUND = True

# Evaluation settings
INCLUDE_HD95 = True

