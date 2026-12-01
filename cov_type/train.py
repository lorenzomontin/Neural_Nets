import random

from config import TrainingConfig
from data import prepare_dataloaders
from model import MLPmulticlass
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
  """Fix random seeds across Python, NumPy, and PyTorch."""
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, str]:
  """Evaluate model on a loader without updating weights."""
  model.eval()
  total_loss = 0.0
  all_preds: list[np.ndarray] = []
  all_targets: list[np.ndarray] = []

  with torch.no_grad():
    for xb, yb in loader:
      xb = xb.to(device)
      yb = yb.to(device)
      logits = model(xb)
      loss = criterion(logits, yb)
      total_loss += loss.item() * xb.size(0)

      preds = torch.argmax(logits, dim=1).cpu().numpy()
      all_preds.append(preds)
      all_targets.append(yb.cpu().numpy())

  # Outside the batch loop so all batches are aggregated
  avg_loss = total_loss / len(loader.dataset)
  y_pred = np.concatenate(all_preds)
  y_true = np.concatenate(all_targets)
  val_acc = float(accuracy_score(y_true, y_pred))
  report = classification_report(y_true, y_pred, zero_division=0)
  return avg_loss, val_acc, report


def train(cfg: TrainingConfig) -> None:
  """Train the MLP, track validation performance, and save the best weights."""
  set_seed(cfg.seed)
  device = torch.device(cfg.device)

  bundle = prepare_dataloaders(cfg)

  model = MLPmulticlass(
      input_features=bundle.input_features,
      hidden_dim=cfg.hidden_dim,
      output_features=cfg.output_features,
      dropout=cfg.dropout,
      activation=cfg.activation,
  ).to(device)

  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(
      model.parameters(),
      lr=cfg.lr,
      weight_decay=cfg.weight_decay,
  )

  cfg.output_dir.mkdir(parents=True, exist_ok=True)
  best_val_loss = float("inf")
  best_path = cfg.output_dir / f"{cfg.run_name}_best.pt"
  final_report = ""

  for epoch in range(1, cfg.epochs + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in bundle.train_loader:
      xb = xb.to(device)
      yb = yb.to(device)
      optimizer.zero_grad()
      logits = model(xb)
      loss = criterion(logits, yb)
      loss.backward()
      optimizer.step()
      train_loss += loss.item() * xb.size(0)

    train_loss /= len(bundle.train_loader.dataset)

    val_loss, val_acc, val_report = evaluate_loader(
        model, bundle.val_loader, criterion, device
    )
    final_report = val_report

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      torch.save(model.state_dict(), best_path)

    if epoch % 10 == 0 or epoch == 1:
      print(
          f"Epoch {epoch:02d}/{cfg.epochs} | "
          f"Train loss: {train_loss:.4f} | "
          f"Val loss: {val_loss:.4f} | "
          f"Val acc: {val_acc:.4f}"
      )

  print(f"\nBest val loss: {best_val_loss:.4f} | Saved to {best_path}")
  print("\nFinal Validation Classification Report:")
  print(final_report)


if __name__ == "__main__":
  train(TrainingConfig())