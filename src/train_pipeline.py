import logging

import torch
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
KAGGLE_INPUT = Path("/kaggle/input/datasets/tunguz/xview2-challenge-dataset-train-and-test")

ON_KAGGLE = KAGGLE_INPUT.exists()

root = KAGGLE_INPUT
images_path = root / "train" / "train" / "images"
labels_path = root / "train" / "train" / "labels"

# train() expects a checkpoint FILE path, not a folder
output_dir = Path("/kaggle/working/assets") if ON_KAGGLE else Path("assets")
checkpoint_path = output_dir / "best_model.pth"


samples = discover_pairs(images_path, labels_path)

logger.info(f"Scenes loaded: {len(samples)} (the full train set has 2799)")


training, val = split_folds(samples, k=5, fold=0)

train_loader = DataLoader(PairDataset(training, n=512, mode="train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(PairDataset(val, n=None, mode="val"), batch_size=2, num_workers=2)  # full 1024 image, batch 2 to save memory
logger.info(f"Loading model")

model = SiameseModel()

# Use every available GPU: DataParallel splits each batch across them
if torch.cuda.device_count() > 1:
    logger.info(f"Using {torch.cuda.device_count()} GPUs")
    model = torch.nn.DataParallel(model)

logger.info(f"Model loaded, starting training")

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

logger.info(f"Training finished, best model saved to {checkpoint_path}")