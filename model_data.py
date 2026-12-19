from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class EvaluationResult:
    model_name: str
    total_samples: int
    correct_predictions: int
    total_loss: float

    def __post_init__(self) -> None:
        if self.total_samples <= 0:
            raise ValueError("Total samples must be positive.")

    @property
    def accuracy(self) -> float:
        return self.correct_predictions / self.total_samples

    @property
    def mse(self) -> float:
        return self.total_loss / self.total_samples

@dataclass
class TrainingProgress:
    model_name: str
    epoch: int
    total_epochs: int
    weights: np.ndarray
    bias: float
    average_loss: float