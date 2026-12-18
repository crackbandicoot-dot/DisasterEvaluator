import logging

from torch.utils.data import DataLoader
from colored_formater import ColoredFormatter
from data_pipeline.dataset import PairDataset, discover_pairs
from data_pipeline.splits import split_folds
from pathlib import Path
    

from models.model.siamese_unet import SiameseModel

from training.train import build_optimizer,train
from training.loss import build_loss
from training.config import BATCH_SIZE,CLASS_WEIGHTS,NUM_CLASSES

#Config logger
handler = logging.StreamHandler()
handler.setFormatter(ColoredFormatter())
logging.root.setLevel(logging.WARNING)
logging.root.handlers = [handler]


train_path = Path("train/images")
test_path = Path("test/labels")

samples = discover_pairs(train_path, test_path)

training, val = split_folds(samples, k=NUM_CLASSES, fold=0) 

train_loader = DataLoader(PairDataset(training, n=512, mode="train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(PairDataset(val, n=None, mode="val"), batch_size=2)  # imagen completa 1024

model = SiameseModel()

optimizer =  build_optimizer(model)
loss_fn = build_loss(CLASS_WEIGHTS)

train(
    model,
    train_loader,
    optimizer,
    loss_fn,
    val_loader,
    "kaggle/ouptut" #TODO maybe change
)