from sklearn.datasets import fetch_covtype
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import numpy as np
from dataclasses import dataclass
from config import TrainingConfig


@dataclass
class DataBundle:
    """Container holding train, validation, and test loaders plus metadata."""
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    input_features: int
    scaler: StandardScaler


def _make_loader(
    x: np.ndarray,
    y: np.ndarray, 
    batch_size: int, 
    shuffle: bool) -> DataLoader:
    """convert features and targets arrays into pytorch tensors"""
    x_tensor = torch.from_numpy(x)
    y_tensor= torch.from_numpy(y)
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
def prepare_dataloaders(cfg: TrainingConfig) -> DataBundle:
    """Load, split, standardize, the dataset"""
    dataset = fetch_covtype()
    x =dataset.data.astype(np.float32)
    # Shift labels from 1..7 to 0..6 and keep int64 for nn.CrossEntropyLoss
    y =dataset.target.astype(np.int64) - 1 
    
    # creating test set first and a remaining for validation
    X_rem, X_test, y_rem, y_test = train_test_split(
        x, y, test_size=cfg.test_size, shuffle=True ,random_state=cfg.seed,stratify=y
    )

    # validation set
    X_train, X_val, y_train, y_val = train_test_split(
        X_rem, y_rem, test_size= cfg.val_size / (1.0 - cfg.test_size),
        random_state=cfg.seed, stratify=y_rem
    )

    # standardize data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Dataloaders
    train_loader = _make_loader(X_train, y_train, cfg.batch_size, shuffle=True)
    val_loader = _make_loader(X_val, y_val, cfg.batch_size, shuffle=True)
    test_loader = _make_loader(X_test, y_test, cfg.batch_size, shuffle=False)

    return DataBundle(
        train_loader= train_loader, 
        val_loader=val_loader, 
        test_loader= test_loader,
        scaler=scaler,
        input_features=x.shape[1])


if __name__ == "__main__":
    config = TrainingConfig()
    bundle = prepare_dataloaders(config)
    xb, yb = next(iter(bundle.train_loader))
    print("Input features:", bundle.input_features)
    print("Train batch X shape:", xb.shape)
    print("Train batch Y shape:", yb.shape)