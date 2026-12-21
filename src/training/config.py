"""Hiperparámetros del entrenamiento. Único lugar donde se cambian valores."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrainingConfig:
    """Configuración de entrenamiento. Todos los campos tienen valores por defecto."""

    num_classes: int = 5
    learning_rate: float = 0.01
    momentum: float = 0.9
    epochs: int = 30
    batch_size: int = 16
    class_weights: List[float] = field(
        default_factory=lambda: [1.0, 1.0, 3.0, 3.0, 3.0]
    )
    device: str = "cuda"
    checkpoint_path: str = "/kaggle/working/DisasterEvaluator/assets/best_model.pth"
    lr_min: float = 1e-5
    resume_from: Optional[str] = None  # ruta a un last_checkpoint.pth