import argparse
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
from training.config import TrainingConfig


def parse_cli_config() -> TrainingConfig:
    """Build a TrainingConfig from CLI args, using TrainingConfig's defaults."""
    defaults = TrainingConfig()

    parser = argparse.ArgumentParser(
        description="DisasterEvaluator training pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-classes", type=int, default=defaults.num_classes)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--momentum", type=float, default=defaults.momentum)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument(
        "--class-weights",
        type=float,
        nargs="+",
        default=defaults.class_weights,
        help="One weight per class, must match --num-classes length.",
    )
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--checkpoint-path", type=str, default=defaults.checkpoint_path)
    args = parser.parse_args()
     
    if len(args.class_weights) != args.num_classes:
        parser.error(
            f"--class-weights has {len(args.class_weights)} entries but "
            f"--num-classes is {args.num_classes}; they must match."
        )

    return TrainingConfig(
        num_classes=args.num_classes,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weights=args.class_weights,
        device=args.device,
        checkpoint_path=args.checkpoint_path,
    )

training_config = parse_cli_config()

# Config logger
handler = logging.StreamHandler()
handler.setFormatter(ColoredFormatter())
logging.root.setLevel(logging.INFO)
logging.root.handlers = [handler]

logger = logging.getLogger(__name__)
tiers=["tier1", "tier3"]


DATASET_PATH = Path("/kaggle/input/datasets/qianlanzz/xbd-dataset/xbd")
ON_KAGGLE = DATASET_PATH.exists()

samples= []
for tier in tiers:
    images_path = DATASET_PATH/ tier /  "images"
    labels_path = DATASET_PATH / tier / "labels"

    samples = samples + discover_pairs(images_path, labels_path)

logger.info(f"Scenes loaded: {len(samples)}")

output_dir = Path("/kaggle/working/DisasterEvaluator/assets") if ON_KAGGLE else Path("assets")
checkpoint_path = output_dir / "best_model.pth"



training, val = split_folds(samples, k=5, fold=0)

train_loader = DataLoader(PairDataset(training, n=512, mode="train"), batch_size=training_config.batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(PairDataset(val, n=None, mode="val"), batch_size=2, num_workers=2)  # full 1024 image, batch 2 to save memory
logger.info(f"Loading model")

model = SiameseModel()

# Use every available GPU: DataParallel splits each batch across them
if torch.cuda.device_count() > 1:
    logger.info(f"Using {torch.cuda.device_count()} GPUs")
    model = torch.nn.DataParallel(model)

logger.info(f"Model loaded, starting training")


optimizer = build_optimizer(model,training_config)
loss_fn = build_loss(training_config.class_weights)

train(
    model,
    train_loader,
    optimizer,
    loss_fn,
    validation_loader=val_loader,
    checkpoint_path=checkpoint_path,
    config=training_config
)

logger.info(f"Training finished, best model saved to {checkpoint_path}")