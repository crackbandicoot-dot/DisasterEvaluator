"""Hiperparámetros del entrenamiento. Único lugar donde se cambian valores."""

from models.model.contracts import NUM_CLASSES

LEARNING_RATE = 0.01
MOMENTUM = 0.9
EPOCHS = 2
BATCH_SIZE = 2
CLASS_WEIGHTS = [1.0] * NUM_CLASSES  
DEVICE = "cpu"
CHECKPOINT_PATH = "checkpoints/best_model.pth"
