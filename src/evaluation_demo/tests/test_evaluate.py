import torch

from evaluation_demo.evaluate import compute_metrics, evaluate_model


def test_metrics_ignore_255_and_calculate_class_iou_f1() -> None:
    targets = torch.tensor([[[0, 1, 2, 255]]])
    predictions = torch.tensor([[[0, 2, 2, 4]]])

    metrics = compute_metrics(predictions, targets)

    assert metrics["evaluated_pixels"] == 3
    assert metrics["per_class"]["fondo"]["iou"] == 1
    assert metrics["per_class"]["fondo"]["f1"] == 1
    assert metrics["per_class"]["sin_dano"]["iou"] == 0
    assert metrics["per_class"]["sin_dano"]["f1"] == 0
    assert metrics["per_class"]["dano_leve"]["iou"] == 0.5
    assert metrics["per_class"]["dano_leve"]["f1"] == 2 / 3
    assert metrics["per_class"]["destruido"]["iou"] is None


def test_metrics_accept_logits_and_validate_labels() -> None:
    logits = torch.tensor([[[[0.0, 0.0]], [[4.0, 0.0]], [[0.0, 4.0]], [[0.0, 0.0]], [[0.0, 0.0]]]])
    targets = torch.tensor([[[1, 2]]])

    metrics = compute_metrics(logits, targets)

    assert metrics["per_class"]["sin_dano"]["iou"] == 1
    assert metrics["per_class"]["dano_leve"]["f1"] == 1
    try:
        compute_metrics(torch.tensor([[[5]]]), torch.tensor([[[0]]]))
    except ValueError as error:
        assert "predicciones" in str(error).lower()
    else:
        raise AssertionError("Expected invalid prediction IDs to be rejected.")


class FixedModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            images.shape[0], 5, images.shape[-2], images.shape[-1]
        )
        logits[:, 1] = 1
        return logits


def test_evaluate_model_accumulates_batches_and_ignores_masked_pixels() -> None:
    images = torch.zeros(2, 2, 3, 32, 32)
    masks = torch.ones(2, 32, 32, dtype=torch.long)
    masks[:, 0, 0] = 255
    loader = [(images, masks)]

    metrics = evaluate_model(FixedModel(), loader, torch.device("cpu"))

    assert metrics["evaluated_pixels"] == 2 * (32 * 32 - 1)
    assert metrics["per_class"]["sin_dano"]["iou"] == 1
