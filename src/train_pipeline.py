import logging

from torch.utils.data import DataLoader
from colored_formater import ColoredFormatter
from data_pipeline.dataset import PairDataset, discover_pairs
from data_pipeline.splits import split_folds
from pathlib import Path

from models.model.siamese_unet import SiameseModel

from training.train import build_optimizer, train
from training.loss import build_loss
from training.config import BATCH_SIZE, CLASS_WEIGHTS

# Config logger
handler = logging.StreamHandler()
handler.setFormatter(ColoredFormatter())
logging.root.setLevel(logging.INFO)
logging.root.handlers = [handler]

logger = logging.getLogger(__name__)
KAGGLE_INPUT = Path("/kaggle/input/xview2-challenge-dataset-train-and-test")

ON_KAGGLE = KAGGLE_INPUT.exists()


def find_root() -> Path:
    """Find the folder that contains train/images, wherever the dataset nests it."""
    base = KAGGLE_INPUT
    for train_dir in base.rglob("train"):
        if (train_dir / "images").is_dir():
            return train_dir.parent
    raise FileNotFoundError(f"No 'train/images' folder found under {base}")


root = find_root()
images_path = root / "train" / "images"
labels_path = root / "train" / "labels"

# train() expects a checkpoint FILE path, not a folder
output_dir = Path("/kaggle/working/output") if ON_KAGGLE else Path("output")
checkpoint_path = output_dir / "best_model.pth"


samples = discover_pairs(images_path, labels_path)

logger.info(f"Scenes loaded: {len(samples)} (the full train set has 2799)")


training, val = split_folds(samples, k=5, fold=0)

train_loader = DataLoader(PairDataset(training, n=512, mode="train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(PairDataset(val, n=None, mode="val"), batch_size=2, num_workers=2)  # full 1024 image, batch 2 to save memory

model = SiameseModel()

optimizer = build_optimizer(model)
loss_fn = build_loss(CLASS_WEIGHTS)

train(
    model,
    train_loader,
    optimizer,
    loss_fn,
    validation_loader=val_loader,
    checkpoint_path=checkpoint_path,
)