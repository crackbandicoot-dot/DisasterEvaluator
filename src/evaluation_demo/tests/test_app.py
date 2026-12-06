import numpy as np
import pytest
import torch

from evaluation_demo.app import create_demo, predict_pair


class FixedModel(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            images.shape[0], 5, images.shape[-2], images.shape[-1]
        )
        logits[:, 4] = 1
        return logits


def test_predict_pair_resizes_inputs_and_returns_damage_areas() -> None:
    pre = np.zeros((48, 64, 3), dtype=np.uint8)
    post = np.full((64, 48, 3), 100, dtype=np.uint8)

    overlay, areas = predict_pair(pre, post, FixedModel(), n=32)

    assert overlay.shape == (32, 32, 3)
    assert areas["Destruido"]["pixeles"] == 32 * 32
    assert areas["Destruido"]["porcentaje"] == 100


def test_predict_pair_rejects_invalid_size_and_model_output() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="potencia de 2"):
        predict_pair(image, image, FixedModel(), n=48)
    with pytest.raises(ValueError, match="logits"):
        predict_pair(image, image, torch.nn.Identity(), n=32)


def test_gradio_demo_builds_in_mock_mode() -> None:
    demo = create_demo()

    assert demo is not None
