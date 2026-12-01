import torch
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    """Configuration for data processing, model design and training"""

    # Reproducibility
    seed: int = 22
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    #Dataset splitting
    test_size: float = 0.2
    val_size: float = 0.1
    batch_size: int = 128

    #Model architecture
    hidden_dim: tuple[int,...] = (128,32)
    output_features: int = 7
    dropout: float = 0.0
    activation: str = "relu"

    # Hyperparameters#
    lr: float= 1e-3
    weight_decay: float = 1e-3
    epochs: int = 50

    # Versions 
    run_name: str = "baseline"
    output_dir: Path=Path("runs")

    #checks: necessary? used in production?

    def __post_init__(self) -> None:
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0].")
        if not (0.0 < self.test_size < 1.0):
            raise ValueError("test_size must be between 0 and 1")
        if not (0.0 < self.val_size < 1.0):
            raise ValueError("val_size must be between 0 and 1")


if __name__=="__main__":
    cfg = TrainingConfig()
    print(cfg)