"""Hiperparámetros del entrenamiento. Único lugar donde se cambian valores."""


NUM_CLASSES=5
LEARNING_RATE = 0.01
MOMENTUM = 0.9
EPOCHS = 30
BATCH_SIZE = 16
CLASS_WEIGHTS = [1.0,1.0,3.0,3.0,3.0]
DEVICE = "cuda"
CHECKPOINT_PATH = "checkpoints/best_model.pth"
