"""Pruebas de dataset.py con datos sintéticos."""
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from data_pipeline.dataset import PairDataset, Sample, check_size, discover_pairs, rasterize_mask
from data_pipeline.splits import event_name, split_folds
from data_pipeline.tests.helpers import SIZE, write_png, write_scene

SQUARE = [(30, 30), (60, 30), (60, 60), (30, 60)]


def _make_sample(tmp_path, name, buildings):
    """Imagen pre y post blancas donde hay edificio y negras fuera (alineadas con la máscara)."""
    inside = rasterize_mask(buildings, SIZE) > 0
    rgb = np.zeros((SIZE, SIZE, 3), np.uint8)
    rgb[inside] = 255
    pre, post = tmp_path / f"{name}_pre.png", tmp_path / f"{name}_post.png"
    write_png(pre, rgb)
    write_png(post, rgb)
    return Sample(pre_path=pre, post_path=post, buildings=tuple(buildings))


def test_rasterize_paints_class_inside_and_zero_outside():
    mask = rasterize_mask([(SQUARE, 3)], SIZE)

    assert mask.shape == (SIZE, SIZE)
    assert mask[45, 45] == 3
    assert mask[5, 5] == 0


def test_rasterize_keeps_small_building_on_top_of_large_one():
    big = ([(10, 10), (100, 10), (100, 100), (10, 100)], 1)
    small = ([(40, 40), (50, 40), (50, 50), (40, 50)], 4)

    for order in ([big, small], [small, big]):
        mask = rasterize_mask(order, SIZE)
        assert mask[45, 45] == 4
        assert mask[20, 20] == 1


def test_rasterize_paints_ignore_value():
    mask = rasterize_mask([(SQUARE, 255)], SIZE)

    assert mask[45, 45] == 255


@pytest.mark.parametrize("n", [0, 3, 100, 2048, -64])
def test_check_size_rejects_invalid_n(n):
    with pytest.raises(ValueError):
        check_size(n)


@pytest.mark.parametrize("n", [1, 64, 128, 1024])
def test_check_size_accepts_powers_of_two(n):
    check_size(n)


def test_train_item_has_contract_shapes_and_types(tmp_path):
    dataset = PairDataset([_make_sample(tmp_path, "a", [(SQUARE, 2)])], n=64, mode="train")

    images, mask = dataset[0]

    assert images.shape == (2, 3, 64, 64)
    assert images.dtype == torch.float32
    assert mask.shape == (64, 64)
    assert mask.dtype == torch.int64


def test_val_item_without_n_returns_full_image(tmp_path):
    dataset = PairDataset([_make_sample(tmp_path, "a", [(SQUARE, 2)])], n=None, mode="val")

    images, mask = dataset[0]

    assert images.shape == (2, 3, SIZE, SIZE)
    assert mask.shape == (SIZE, SIZE)


def test_dataloader_stacks_batches_to_contract(tmp_path):
    samples = [_make_sample(tmp_path, f"s{i}", [(SQUARE, 2)]) for i in range(2)]
    loader = DataLoader(PairDataset(samples, n=64, mode="train"), batch_size=2)

    images, masks = next(iter(loader))

    assert images.shape == (2, 2, 3, 64, 64)
    assert masks.shape == (2, 64, 64)


def test_mask_values_stay_in_allowed_set(tmp_path):
    buildings = [(SQUARE, 1), ([(70, 70), (90, 70), (90, 90), (70, 90)], 255)]
    dataset = PairDataset([_make_sample(tmp_path, "a", buildings)], n=64, mode="train")

    for _ in range(10):
        _, mask = dataset[0]
        assert set(mask.unique().tolist()) <= {0, 1, 2, 3, 4, 255}


def _iou(a, b):
    union = (a | b).sum().item()
    return 1.0 if union == 0 else (a & b).sum().item() / union


def _painted(channel):
    """Píxeles blancos de la imagen sintética, deshaciendo la normalización ImageNet."""
    return channel > 0.5


def test_mask_stays_aligned_with_pre_under_augmentation(tmp_path):
    big_square = [(20, 20), (100, 20), (100, 100), (20, 100)]
    dataset = PairDataset([_make_sample(tmp_path, "a", [(big_square, 2)])], n=64, mode="train", seed=7)

    for idx_seed in range(20):
        dataset.seed = idx_seed
        images, mask = dataset[0]
        assert _iou(_painted(images[0, 0]), mask == 2) > 0.9


def test_post_receives_its_own_small_jitter(tmp_path):
    big_square = [(20, 20), (100, 20), (100, 100), (20, 100)]
    dataset = PairDataset([_make_sample(tmp_path, "a", [(big_square, 2)])], n=None, mode="train")

    differs = 0
    for idx_seed in range(10):
        dataset.seed = idx_seed
        images, _ = dataset[0]
        pre, post = _painted(images[0, 0]), _painted(images[1, 0])
        assert _iou(pre, post) > 0.6  # desplazamiento pequeño: el edificio sigue reconocible
        differs += not torch.equal(pre, post)
    assert differs > 0


def test_random_scale_changes_building_size(tmp_path):
    big_square = [(20, 20), (100, 20), (100, 100), (20, 100)]
    dataset = PairDataset([_make_sample(tmp_path, "a", [(big_square, 2)])], n=None, mode="train")

    areas = set()
    for idx_seed in range(10):
        dataset.seed = idx_seed
        _, mask = dataset[0]
        areas.add(int((mask == 2).sum()))
    assert len(areas) > 1


def test_val_mode_is_deterministic(tmp_path):
    dataset = PairDataset([_make_sample(tmp_path, "a", [(SQUARE, 2)])], n=64, mode="val")

    first, second = dataset[0], dataset[0]

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


def test_missing_image_raises_file_not_found(tmp_path):
    sample = Sample(pre_path=tmp_path / "no_existe.png", post_path=tmp_path / "x.png", buildings=())

    with pytest.raises(FileNotFoundError):
        PairDataset([sample], n=64, mode="train")[0]



def test_discover_pairs_in_flat_folder(tmp_path):
    write_scene(tmp_path, tmp_path, "fire_00000001")
    write_scene(tmp_path, tmp_path, "fire_00000000")

    samples = discover_pairs(tmp_path)

    assert [s.pre_path.name for s in samples] == [
        "fire_00000000_pre_disaster.png",
        "fire_00000001_pre_disaster.png",
    ]
    assert samples[0].buildings[0][1] == 4


def test_discover_pairs_with_separate_images_and_labels(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    write_scene(images, labels, "flood_00000000", subtype="minor-damage")

    samples = discover_pairs(images, labels)

    assert len(samples) == 1
    assert samples[0].post_path == images / "flood_00000000_post_disaster.png"
    assert samples[0].buildings[0][1] == 2


def test_discover_pairs_skips_scene_without_images(tmp_path, caplog):
    write_scene(tmp_path, tmp_path, "fire_00000000")
    (tmp_path / "fire_00000000_pre_disaster.png").unlink()

    samples = discover_pairs(tmp_path)

    assert samples == []
    assert "fire_00000000" in caplog.text


def test_discover_pairs_skips_scene_without_pre_label(tmp_path, caplog):
    write_scene(tmp_path, tmp_path, "fire_00000000")
    (tmp_path / "fire_00000000_pre_disaster.json").unlink()

    samples = discover_pairs(tmp_path)

    assert samples == []
    assert "fire_00000000" in caplog.text


def test_discover_pairs_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_pairs(tmp_path / "no_existe")


def _fake_sample(event, index, damaged):
    name = f"{event}_{index:08d}_pre_disaster.png"
    buildings = tuple((SQUARE, 4) for _ in range(damaged)) + ((SQUARE, 1),)
    return Sample(pre_path=Path(name), post_path=Path(name.replace("_pre_", "_post_")), buildings=buildings)


def test_event_name_from_scene_file():
    assert event_name(_fake_sample("socal-fire", 647, 0)) == "socal-fire"


def test_split_folds_is_a_disjoint_partition():
    samples = [_fake_sample(e, i, i % 4) for e in ("fire", "flood") for i in range(23)]

    val_sets = [split_folds(samples, k=5, fold=f)[1] for f in range(5)]

    all_val = [s for val in val_sets for s in val]
    assert sorted(s.pre_path.name for s in all_val) == sorted(s.pre_path.name for s in samples)
    for f in range(5):
        train, val = split_folds(samples, k=5, fold=f)
        assert not {s.pre_path for s in train} & {s.pre_path for s in val}
        assert len(train) + len(val) == len(samples)


def test_split_folds_spreads_every_event_and_damage_across_folds():
    samples = [_fake_sample(e, i, i % 4) for e in ("fire", "flood") for i in range(20)]

    for f in range(5):
        _, val = split_folds(samples, k=5, fold=f)
        assert {event_name(s) for s in val} == {"fire", "flood"}
        assert len(val) == 8
        assert any(any(d == 4 for _, d in s.buildings) for s in val)


def test_split_folds_is_deterministic():
    samples = [_fake_sample("fire", i, i % 3) for i in range(17)]

    assert split_folds(samples, k=5, fold=2) == split_folds(list(reversed(samples)), k=5, fold=2)


@pytest.mark.parametrize("k, fold", [(1, 0), (5, 5), (5, -1)])
def test_split_folds_rejects_invalid_arguments(k, fold):
    with pytest.raises(ValueError):
        split_folds([_fake_sample("fire", 0, 0)], k=k, fold=fold)


@pytest.mark.parametrize("mode", ["train", "val"])
def test_n_larger_than_image_raises_in_both_modes(tmp_path, mode):
    dataset = PairDataset([_make_sample(tmp_path, "a", [(SQUARE, 2)])], n=256, mode=mode)

    with pytest.raises(ValueError, match="mayor que la imagen"):
        dataset[0]


def test_invalid_mode_raises(tmp_path):
    with pytest.raises(ValueError):
        PairDataset([], n=64, mode="test")
