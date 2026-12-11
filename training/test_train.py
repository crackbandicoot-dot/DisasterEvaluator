from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn

from models.model.contracts import IGNORE_INDEX, NUM_CLASSES
from training.losses import CombinedCrossEntropyDiceLoss, class_weights_from_counts
from training.train import TrainingConfig, load_model_checkpoint, train_model


class MiniModeloSiamés(nn.Module):
    """Small independent model with a shared branch for the two dates."""

    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Conv2d(16, NUM_CLASSES, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        before = self.branch(images[:, 0])
        after = self.branch(images[:, 1])
        return self.head(torch.cat((before, after), dim=1))


class MockDataLoader:
    """Repeat one deterministic, separable batch without external data."""

    def __init__(self, *, batch_size: int = 2, image_size: int = 64) -> None:
        if image_size < 32 or (image_size & (image_size - 1)) != 0:
            raise ValueError("image_size debe ser una potencia de dos y al menos 32.")
        rows = torch.arange(image_size).view(image_size, 1)
        masks = torch.div(rows * NUM_CLASSES, image_size, rounding_mode="floor")
        masks = masks.expand(image_size, image_size).long()
        codes = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
            ]
        )
        after = codes[masks].permute(2, 0, 1)
        before = torch.zeros_like(after)
        sample = torch.stack((before, after), dim=0)
        self.images = sample.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)
        self.masks = masks.unsqueeze(0).repeat(batch_size, 1, 1)
        self.masks[:, ::11, ::13] = IGNORE_INDEX

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        yield self.images.clone(), self.masks.clone()


def test_combined_loss_ignores_255_in_both_terms() -> None:
    criterion = CombinedCrossEntropyDiceLoss((1, 1, 1, 1, 1))
    targets = torch.tensor([[[255, 1], [2, 3]]], dtype=torch.long)
    logits = torch.randn(1, NUM_CLASSES, 2, 2)
    baseline_ce, baseline_dice = criterion.components(logits, targets)

    changed_logits = logits.clone()
    changed_logits[:, :, 0, 0] = float("nan")
    changed_ce, changed_dice = criterion.components(changed_logits, targets)
    assert torch.isfinite(baseline_ce)
    assert torch.isfinite(baseline_dice)
    assert torch.equal(baseline_ce, changed_ce)
    assert torch.equal(baseline_dice, changed_dice)


def _run_synthetic_case(tmp_path, *, seed: int = 31) -> None:
    torch.manual_seed(seed)
    loader = MockDataLoader()
    assert loader.images.shape == (2, 2, 3, 64, 64)
    assert loader.masks.shape == (2, 64, 64)
    model = MiniModeloSiamés()
    original_parameters = [parameter.detach().clone() for parameter in model.parameters()]
    counts = torch.bincount(loader.masks[loader.masks != IGNORE_INDEX], minlength=NUM_CLASSES)
    class_weights = tuple(class_weights_from_counts(counts).tolist())
    criterion = CombinedCrossEntropyDiceLoss(class_weights)

    model.eval()
    with torch.no_grad():
        initial_logits = model(loader.images)
        assert initial_logits.shape == (2, NUM_CLASSES, 64, 64)
        initial_loss_tensor = criterion(initial_logits, loader.masks)
        assert torch.isfinite(initial_loss_tensor)
        initial_loss = initial_loss_tensor.item()

    checkpoint_path = tmp_path / "test_model.pth"
    result = train_model(
        model,
        loader,
        config=TrainingConfig(
            class_weights=class_weights,
            epochs=2,
            learning_rate=0.02,
            checkpoint_path=checkpoint_path,
        ),
        device="cpu",
    )

    assert len(result.history) == 2
    assert all(metric.train_batches == 1 for metric in result.history)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(original_parameters, model.parameters())
    )
    with torch.no_grad():
        model.eval()
        final_loss = criterion(model(loader.images), loader.masks).item()
    assert final_loss < initial_loss
    assert not model.training

    assert checkpoint_path.is_file()
    restored = MiniModeloSiamés()
    checkpoint = load_model_checkpoint(restored, checkpoint_path)
    assert checkpoint["epoch"] == 2
    for expected, actual in zip(model.state_dict().values(), restored.state_dict().values()):
        assert torch.equal(expected.cpu(), actual.cpu())


def test_two_epoch_synthetic_training_and_checkpoint(tmp_path) -> None:
    _run_synthetic_case(tmp_path, seed=31)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as output_dir:
        test_combined_loss_ignores_255_in_both_terms()
        test_two_epoch_synthetic_training_and_checkpoint(Path(output_dir))
    print("Prueba sintética de entrenamiento completada.")
