"""Prueba independiente de Persona 3: la pérdida baja, los pesos cambian y el modelo se guarda."""

import tempfile
from pathlib import Path

import torch

from models.model.siamese_unet import SiameseModel
from training import config
from training.loss import build_loss
from training.mock_data import MockDataLoader
from training.train import build_optimizer, train


def main():
    torch.manual_seed(0)

    model = SiameseModel(encoder_weights=None)
    loader = MockDataLoader(num_batches=4, batch_size=config.BATCH_SIZE, size=64, seed=0)
    validation_loader = MockDataLoader(
        num_batches=2, batch_size=config.BATCH_SIZE, size=64, seed=1
    )
    loss_fn = build_loss(config.CLASS_WEIGHTS)
    optimizer = build_optimizer(model)

    before = [p.detach().clone() for p in model.parameters()]
    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "best_model.pth"
        losses = train(
            model,
            loader,
            optimizer,
            loss_fn,
            validation_loader=validation_loader,
            checkpoint_path=checkpoint_path,
        )
        assert checkpoint_path.exists(), "no se guardó el mejor checkpoint"
        saved_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    after = list(model.parameters())

    assert losses[-1] < losses[0], f"la pérdida no bajó: {losses}"
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), "los pesos no cambiaron"
    assert not model.training, "el modelo no quedó en modo evaluación"
    assert all(
        torch.equal(saved_state[name], parameter.detach().cpu())
        for name, parameter in model.state_dict().items()
    ), "el modelo no quedó con los pesos del mejor checkpoint"

    print(f"Pérdidas por época: {[round(x, 4) for x in losses]}")
    print("OK")


if __name__ == "__main__":
    main()
