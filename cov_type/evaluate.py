from data import prepare_dataloaders
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import classification_report, accuracy_score
from config import TrainingConfig
from model import MLPmulticlass
from pathlib import Path

def evaluation_checkpoint(
    cfg: TrainingConfig,
    checkpoint_path: Path | None = None) -> dict[float, float, str]:
    """Load save model weights and evaluate once on the test set"""
    device = torch.device(cfg.device)
    bundle = prepare_dataloaders(cfg)

    # Matching architecture, using saved weights
    model = MLPmulticlass(
        input_features= bundle.input_features,
        hidden_dim = cfg.hidden_dim,
        output_features=cfg.output_features,
        dropout=cfg.dropout,
        activation=cfg.activation
    ).to(device)

    checkpoint = (
        checkpoint_path if checkpoint_path is not None
        else cfg.output_dir / f"{cfg.run_name}_best.pt")

    state_dict = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # Running inference on test_loader without gradients and dropout
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for xb, yb in bundle.test_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss= criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.cpu().numpy())

    test_loss = total_loss / len(bundle.test_loader.dataset)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    test_acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, zero_division=0)
    return test_loss, test_acc, report


if __name__ == "__main__":
    test_loss, test_acc, report = evaluation_checkpoint(TrainingConfig())
    print(f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}")
    print("\nFinal Test Classification Report:")
    print(report)
