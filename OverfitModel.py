"""From-scratch ResNet-18 baseline for STL-10, built to overfit.

This is the reference point for the transfer-learning experiments.  It is the
same ResNet-18 architecture as the transfer models, but with random weights
(no ImageNet pretraining), every layer trained, and no regularization: no
augmentation, no dropout, no weight decay, no early stopping.  With 11.2M
parameters and only 4,500 training images, training accuracy should approach
100% while validation accuracy stalls and validation loss rises.

The split (4,500 / 500 / 8,000, SPLIT_SEED=1234), seeds, input size, and
training loop match the transfer-learning script, so results are directly
comparable.  This file is self-contained.

Run on Kaggle (GPU T4, Internet ON):
    !python scratch_resnet18_stl10.py
"""

import csv
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, Subset


IMAGE_SIZE = 224        # same input size as the transfer models
NUM_CLASSES = 10
FEATURE_DIM = 512       # ResNet-18 global-average-pooled feature size
VAL_PER_CLASS = 50      # 50 x 10 = 500 validation images held out of 5,000
SPLIT_SEED = 1234       # fixed, so every run sees the same validation images
SCRATCH_EPOCHS = 30     # long enough for the train/validation gap to open up
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch so that one experimental run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_stl10(
        split: str,
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
        data_dir: str | Path = "data",
) -> Dataset:
    """Download/load one STL-10 split through ``torchvision``.

    ``split`` is ``"train"`` or ``"test"``.  With ``augment=True`` images use
    random resized crops and horizontal flips; otherwise a deterministic resize.
    Returned items are normalized ``float32`` tensors of shape
    ``(3, image_size, image_size)`` and integer labels 0-9.  Raise
    ``ValueError`` for an unknown split or non-positive image size.
    """
    from torchvision import datasets, transforms

    if split not in {"train", "test"}:
        raise ValueError(f"unknown split: {split}")
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if augment:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            normalize,
        ])
    return datasets.STL10(str(data_dir), split=split, transform=transform, download=True)


def _stratified_split(labels: np.ndarray, per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ``per_class`` indices of every class; return ``(train, validation)``."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.flatnonzero(labels == c))
        val_idx.extend(idx[:per_class])
        train_idx.extend(idx[per_class:])
    return np.array(train_idx), np.array(val_idx)


def _balanced_subset(indices: np.ndarray, labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Return ``size`` indices with an equal count per class (for the data-size study)."""
    per_class = size // NUM_CLASSES
    rng = np.random.default_rng(seed)
    out = []
    for c in range(NUM_CLASSES):
        out.extend(rng.choice(indices[labels[indices] == c], per_class, replace=False))
    return np.array(out)


def make_stl10_loaders(
        batch_size: int = 64,
        image_size: int = IMAGE_SIZE,
        train_size: int | None = None,
        augment: bool = False,
        seed: int = 0,
        num_workers: int = 2,
        data_dir: str | Path = "data",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return shuffled train, ordered validation, and ordered test loaders.

    The 5,000 labeled training images are split once (``SPLIT_SEED``) into
    4,500 train / 500 validation, 50 per class.  ``train_size`` optionally takes
    a class-balanced subset of the 4,500, drawn with ``seed``.  Augmentation, if
    requested, applies to training only.  The test loader is for the final
    numbers only.  Raise ``ValueError`` for invalid loader or size settings.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    train_view = load_stl10("train", image_size, augment, data_dir)
    eval_view = load_stl10("train", image_size, False, data_dir)
    test_data = load_stl10("test", image_size, False, data_dir)

    labels = np.asarray(train_view.labels)
    train_idx, val_idx = _stratified_split(labels, VAL_PER_CLASS, SPLIT_SEED)
    if train_size is not None:
        if not NUM_CLASSES <= train_size <= len(train_idx):
            raise ValueError(f"train_size must be in [{NUM_CLASSES}, {len(train_idx)}]")
        train_idx = _balanced_subset(train_idx, labels, train_size, seed)

    pin = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(train_view, train_idx.tolist()), batch_size=batch_size, shuffle=True,
        generator=generator, num_workers=num_workers, pin_memory=pin,
    )
    validation_loader = DataLoader(
        Subset(eval_view, val_idx.tolist()), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin,
    )
    return train_loader, validation_loader, test_loader


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the number of scalar parameters that will be optimized."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class ScratchResNet18Classifier(nn.Module):
    """A randomly initialized ResNet-18 with packaged training choices.

    Same architecture as the transfer models (stem, four residual stages,
    global average pooling, ``Linear(512, 10)``), but no pretrained weights and
    every parameter trained.  Defaults are chosen to overfit: no dropout, no
    weight decay, no scheduler.
    """

    def __init__(
            self,
            num_classes: int = NUM_CLASSES,
            dropout: float = 0.0,
            optimizer_name: str = "adamw",
            learning_rate: float = 1e-3,
            weight_decay: float = 0.0,
            momentum: float = 0.9,
    ) -> None:
        """Build the random-weight ResNet-18 and save its optimizer configuration.

        ``num_classes`` must exceed one, ``dropout`` must be in ``[0, 1)``,
        ``optimizer_name`` is ``"sgd"`` or ``"adamw"``, the learning rate is
        positive, and weight decay is non-negative.
        """
        super().__init__()
        from torchvision import models

        if num_classes <= 1:
            raise ValueError("num_classes must exceed one")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if optimizer_name not in ("sgd", "adamw"):
            raise ValueError("optimizer_name must be 'sgd' or 'adamw'")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")

        self.optimizer_name = optimizer_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.momentum = momentum

        resnet = models.resnet18(weights=None)   # no transfer learning: random initialization
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(FEATURE_DIM, num_classes),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits with shape ``(N, num_classes)``."""
        return self.classifier(self.features(X))

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return mean cross-entropy loss from logits and integer class labels."""
        return self.loss_fn(logits, labels)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, int, int]:
        """Return differentiable loss, correct-prediction count, and example count."""
        X, y = batch
        logits = self(X)
        loss = self.loss(logits, y)
        correct = (logits.argmax(dim=1) == y).sum().item()
        return loss, correct, len(y)

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, int, int]:
        """Return validation metrics for one batch; the caller controls eval mode."""
        return self.training_step(batch)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Create this model's SGD or AdamW optimizer over all trainable parameters."""
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(
                self.parameters(), lr=self.learning_rate, momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

    def configure_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        """Return an optional epoch-level scheduler; this baseline uses none."""
        return None


def _move_batch(
        batch: tuple[torch.Tensor, torch.Tensor], device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a data-loader batch to ``device``. Kept separate for a readable loop."""
    X, labels = batch
    return X.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def evaluate(
        model: nn.Module, data_loader: DataLoader, device: torch.device | str = "cpu"
) -> dict[str, float]:
    """Evaluate all examples without gradients and restore the previous mode.

    Return example-weighted ``{"loss": ..., "accuracy": ...}``. Raise
    ``ValueError`` for an empty loader.
    """
    was_training = model.training
    model.eval()
    loss_total = 0.0
    correct_total = 0
    example_total = 0
    with torch.no_grad():
        for batch in data_loader:
            loss, correct, total = model.validation_step(_move_batch(batch, device))
            loss_total += loss.item() * total
            correct_total += correct
            example_total += total
    if was_training:
        model.train()
    if example_total == 0:
        raise ValueError("cannot evaluate an empty data loader")
    return {"loss": loss_total / example_total, "accuracy": correct_total / example_total}


def train_model(
        model: nn.Module,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        n_epochs: int,
        device: torch.device | str = "cpu",
) -> dict[str, list[float]]:
    """Train for ``n_epochs`` and record sample-weighted epoch metrics.

    Move ``model`` to ``device``, use its packaged optimizer and optional
    epoch-level scheduler, and return lists named ``train_loss``,
    ``train_accuracy``, ``validation_loss``, ``validation_accuracy``, and
    ``epoch_seconds``. Raise ``ValueError`` for non-positive epochs or an empty
    training loader.
    """
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")
    model.to(device)
    optimizer = model.configure_optimizers()
    scheduler = model.configure_scheduler(optimizer)
    history = {
        "train_loss": [], "train_accuracy": [], "validation_loss": [],
        "validation_accuracy": [], "epoch_seconds": [],
    }
    for epoch in range(n_epochs):
        epoch_start = time.perf_counter()
        model.train()
        loss_total = 0.0
        correct_total = 0
        example_total = 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss, correct, total = model.training_step(_move_batch(batch, device))
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * total
            correct_total += correct
            example_total += total
        if example_total == 0:
            raise ValueError("cannot train on an empty data loader")
        validation_metrics = evaluate(model, validation_loader, device)
        history["train_loss"].append(loss_total / example_total)
        history["train_accuracy"].append(correct_total / example_total)
        history["validation_loss"].append(validation_metrics["loss"])
        history["validation_accuracy"].append(validation_metrics["accuracy"])
        history["epoch_seconds"].append(time.perf_counter() - epoch_start)
        print(
            f"  epoch {epoch + 1}/{n_epochs} | train loss {history['train_loss'][-1]:.4f} "
            f"acc {history['train_accuracy'][-1]:.4f} | val loss {validation_metrics['loss']:.4f} "
            f"acc {validation_metrics['accuracy']:.4f} | {history['epoch_seconds'][-1]:.1f}s"
        )
        if scheduler is not None:
            scheduler.step()
    return history


def _plot_history(history_rows: list[dict[str, float]], path: Path) -> None:
    """Save train vs. validation loss and accuracy curves, one color per seed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for seed in sorted({row["seed"] for row in history_rows}):
        rows = [row for row in history_rows if row["seed"] == seed]
        epochs = [row["epoch"] for row in rows]
        for ax, key in ((ax_loss, "loss"), (ax_acc, "accuracy")):
            train_line, = ax.plot(epochs, [row[f"train_{key}"] for row in rows], "--", alpha=0.7)
            ax.plot(epochs, [row[f"validation_{key}"] for row in rows], color=train_line.get_color(), label=f"seed {seed}")
    ax_loss.set(title="Loss (dashed = train, solid = validation)", xlabel="epoch", ylabel="cross-entropy")
    ax_acc.set(title="Accuracy (dashed = train, solid = validation)", xlabel="epoch", ylabel="accuracy")
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def run_scratch_baseline(
        seeds: Sequence[int] = (0, 1, 2),
        n_epochs: int = SCRATCH_EPOCHS,
        image_size: int = IMAGE_SIZE,
        train_size: int | None = None,
        out_dir: str | Path = "results_scratch",
        device: torch.device | str | None = None,
) -> list[dict[str, float]]:
    """Train the from-scratch ResNet-18 once per seed, test each once, and save results.

    Writes ``history.csv``, ``summary.csv``, and ``curves.png`` to ``out_dir``.
    The summary records the final train/validation gap and the epoch where
    validation loss bottomed out, which is where overfitting begins.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_rows, summary_rows = [], []
    for seed in seeds:
        print(f"\n=== seed {seed} ===")
        set_seed(seed)
        train_loader, validation_loader, test_loader = make_stl10_loaders(
            image_size=image_size, train_size=train_size, augment=False, seed=seed,
        )
        model = ScratchResNet18Classifier()
        print(f"  trainable parameters: {count_trainable_parameters(model):,}")
        history = train_model(model, train_loader, validation_loader, n_epochs, device)
        test_metrics = evaluate(model, test_loader, device)
        print(f"  test loss {test_metrics['loss']:.4f} acc {test_metrics['accuracy']:.4f}")
        for epoch in range(n_epochs):
            history_rows.append({"seed": seed, "epoch": epoch + 1, **{k: v[epoch] for k, v in history.items()}})
        summary_rows.append({
            "seed": seed,
            "train_size": len(train_loader.dataset),
            "final_train_accuracy": history["train_accuracy"][-1],
            "final_validation_accuracy": history["validation_accuracy"][-1],
            "accuracy_gap": history["train_accuracy"][-1] - history["validation_accuracy"][-1],
            "min_validation_loss_epoch": int(np.argmin(history["validation_loss"])) + 1,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
        })

    for name, rows in (("history.csv", history_rows), ("summary.csv", summary_rows)):
        with open(out_dir / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _plot_history(history_rows, out_dir / "curves.png")

    def mean_std(key: str) -> str:
        values = np.array([row[key] for row in summary_rows])
        return f"{values.mean():.4f} +- {values.std(ddof=1):.4f}"

    print(f"\nOver {len(seeds)} seeds:")
    print(f"  final train accuracy      {mean_std('final_train_accuracy')}")
    print(f"  final validation accuracy {mean_std('final_validation_accuracy')}")
    print(f"  train - validation gap    {mean_std('accuracy_gap')}")
    print(f"  test accuracy             {mean_std('test_accuracy')}")
    return summary_rows


if __name__ == "__main__":
    run_scratch_baseline()
