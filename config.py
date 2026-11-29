from torch import dropout
from dataclasses import dataclass
import torch
from pathlib import Path

@dataclass
class TrainConfig:
    """Central configuration for data, model, and training"""

    # Reproducibility and compute
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Dataset and DataLoader 
    test_size: float = 0.2
    val_size: float = 0.1
    batch_size = 32

    # Model architecture 
    hidden_dim: tuple[int,...] = (64,32)
    output_features: int = 1
    dropout: float = 0.2
    activation: str = "relu"

    # Optimizer and training loop
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 40

    #Artifacts and version
    run_name: str = "baseline"
    output_dir: Path= Path("artifacts")

    def __post_init__(self) -> None:
        if not (0.0 < self.test_size < 1.0):
            raise ValueError("test_size must be between 0 and 1.")
        if not (0.0 <= self.val_size < 1.0):
            raise ValueError("val_size must be between 0 and 1.")
        if self.test_size + self.val_size >= 1.0:
            raise ValueError("test_size + val_size must be less than 1.0.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0).")
        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.run_name != "baseline":
            print("Testing run:", self.run_name)


# Notice what __post_init__ does: right after @dataclass creates the object, 
# Python runs __post_init__ to catch bad hyperparameters early—before you 
# waste 40 epochs training on a typo

if __name__ == "__main__":
  cfg = TrainConfig()
  print(cfg)