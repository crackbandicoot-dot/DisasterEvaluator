"""Pruebas de check_loader.py con escenas sintéticas."""
import logging
import sys

import cv2
import pytest
import torch

from data_pipeline import check_loader
from data_pipeline.tests.helpers import write_scene


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["check_loader", *map(str, args)])
    check_loader.main()


def test_main_writes_overlays_and_reports_counts(tmp_path, monkeypatch, caplog):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    for i in range(2):
        write_scene(data, data, f"fire_{i:08d}", subtype="major-damage")

    with caplog.at_level(logging.INFO):
        _run(monkeypatch, data, "--n", 64, "--out", out)

    assert sorted(p.name for p in out.iterdir()) == ["overlay_0.png", "overlay_1.png"]
    assert cv2.imread(str(out / "overlay_0.png")).shape == (64, 128, 3)  # pre y post lado a lado
    assert "OK: 2 escenas" in caplog.text
    assert "daño mayor" in caplog.text


def test_main_exits_when_no_scenes(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, "--out", tmp_path / "out")


def test_main_explains_the_required_files_when_scenes_are_incomplete(tmp_path, monkeypatch):
    write_scene(tmp_path, tmp_path, "fire_00000000")
    (tmp_path / "fire_00000000_pre_disaster.json").unlink()  # como la muestra compartida, sin JSON pre

    with pytest.raises(SystemExit, match="_pre_disaster.json"):
        _run(monkeypatch, tmp_path, "--out", tmp_path / "out")


def test_check_batch_rejects_wrong_shape():
    with pytest.raises(ValueError):
        check_loader.check_batch(torch.zeros(2, 2, 3, 32, 32), torch.zeros(2, 32, 32), n=64)


def test_check_batch_rejects_unexpected_mask_values():
    masks = torch.full((1, 8, 8), 7)

    with pytest.raises(ValueError):
        check_loader.check_batch(torch.zeros(1, 2, 3, 8, 8), masks, n=8)
