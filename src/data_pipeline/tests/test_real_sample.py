"""Pruebas de integración con la muestra real de `test_data/train`.

`test_data/` no se sube a git, así que estas pruebas se saltan si la muestra no está.
Para correr solo estas: `python -m pytest data_pipeline/tests/test_real_sample.py`.
"""
import logging
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import MAX_SIZE, PairDataset, discover_pairs
from data_pipeline.labels import DAMAGE_CLASSES, MASK_VALUES
from data_pipeline.splits import split_folds

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "test_data" / "train"
N = 256
BATCH_SIZE = 4
K = 5

pytestmark = pytest.mark.skipif(not SAMPLE_DIR.is_dir(), reason=f"falta la muestra real en {SAMPLE_DIR}")


@pytest.fixture(scope="module")
def samples():
    return discover_pairs(SAMPLE_DIR)


def test_every_scene_in_the_sample_is_loaded_without_warnings(caplog):
    expected = len(list(SAMPLE_DIR.glob("*_post_disaster.json")))

    with caplog.at_level(logging.WARNING):
        loaded = discover_pairs(SAMPLE_DIR)

    assert len(loaded) == expected > 0
    assert not caplog.records, caplog.text


def test_post_damage_reaches_the_buildings(samples):
    damages = {damage for sample in samples for _, damage in sample.buildings}

    assert set(DAMAGE_CLASSES.values()) <= damages  # si fallara el emparejamiento por uid, todo sería 255


def test_train_batches_follow_the_contract(samples):
    loader = DataLoader(PairDataset(samples, n=N, mode="train", seed=0), batch_size=BATCH_SIZE)

    for images, masks in loader:
        batch = images.shape[0]
        assert images.shape == (batch, 2, 3, N, N)
        assert images.dtype == torch.float32
        assert masks.shape == (batch, N, N)
        assert masks.dtype == torch.int64
        assert set(masks.unique().tolist()) <= MASK_VALUES


def test_val_without_n_returns_the_full_native_image(samples):
    images, mask = PairDataset(samples[:1], n=None, mode="val")[0]

    assert images.shape == (2, 3, MAX_SIZE, MAX_SIZE)
    assert mask.shape == (MAX_SIZE, MAX_SIZE)


def test_folds_partition_the_sample(samples):
    val_folds = [split_folds(samples, k=K, fold=f)[1] for f in range(K)]

    assert sorted(s.pre_path for val in val_folds for s in val) == sorted(s.pre_path for s in samples)
