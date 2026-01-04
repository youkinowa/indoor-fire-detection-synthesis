import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass
class TrainConfig:
    num_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    class_weights: Optional[Sequence[float]] = None
    fine_tune_epochs: int = 0


class SupervisedTrainer:
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

    def train(self, train_loader, val_loader, cfg: TrainConfig):
        if cfg.class_weights is not None:
            weight_tensor = torch.FloatTensor(cfg.class_weights).to(self.device)
            criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None

        for epoch in range(cfg.num_epochs):
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch in train_loader:
                batch_features, batch_labels = batch
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()

            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for batch_features, batch_labels in val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    outputs = self.model(batch_features)
                    loss = criterion(outputs, batch_labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()

            avg_train_loss = train_loss / max(1, len(train_loader))
            avg_val_loss = val_loss / max(1, len(val_loader))
            train_accuracy = 100 * train_correct / max(1, train_total)
            val_accuracy = 100 * val_correct / max(1, val_total)

            self.train_losses.append(avg_train_loss)
            self.val_losses.append(avg_val_loss)
            self.train_accuracies.append(train_accuracy)
            self.val_accuracies.append(val_accuracy)

            scheduler.step(avg_val_loss)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if cfg.early_stopping_patience and patience_counter >= cfg.early_stopping_patience:
                break

        # load best
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self.model

    def train_two_stage(self, train_mixed_loader, train_real_loader, val_loader, cfg: TrainConfig):
        # Stage 1: mixed
        self.train(train_mixed_loader, val_loader, cfg)
        if cfg.fine_tune_epochs and cfg.fine_tune_epochs > 0:
            fine_cfg = TrainConfig(
                num_epochs=cfg.fine_tune_epochs,
                learning_rate=max(cfg.learning_rate * 0.5, 1e-5),
                weight_decay=cfg.weight_decay,
                early_stopping_patience=max(2, min(5, cfg.early_stopping_patience // 2)),
                class_weights=cfg.class_weights,
                fine_tune_epochs=0,
            )
            self.train(train_real_loader, val_loader, fine_cfg)
        return self.model


