"""Pruebas de labels.py: parseo de polígonos WKT, mapeo de subtipos y lectura de etiquetas."""
import json

import numpy as np
import pytest

from data_pipeline.labels import IGNORE_INDEX, damage_class, load_buildings, parse_wkt_polygon
from data_pipeline.tests.helpers import write_label

SQUARE_WKT = "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"
SHIFTED_WKT = "POLYGON ((5 5, 15 5, 15 15, 5 15, 5 5))"


def _feature(uid, subtype=None, wkt=SQUARE_WKT, feature_type="building"):
    properties = {"feature_type": feature_type, "uid": uid}
    if subtype is not None:
        properties["subtype"] = subtype
    return {"properties": properties, "wkt": wkt}


def _write_pair(tmp_path, pre_features, post_features):
    pre = write_label(tmp_path / "s_pre_disaster.json", pre_features)
    post = write_label(tmp_path / "s_post_disaster.json", post_features)
    return pre, post


def test_parses_simple_polygon():
    points = parse_wkt_polygon("POLYGON ((10 10, 20 10, 20 20, 10 20, 10 10))")

    assert points[0] == (10.0, 10.0)
    assert len(points) == 5


def test_keeps_only_outer_ring_and_drops_z():
    wkt = "POLYGON Z ((0 0 5, 8 0 5, 8 8 5, 0 0 5), (2 2 5, 3 2 5, 3 3 5, 2 2 5))"

    points = parse_wkt_polygon(wkt)

    assert points == [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 0.0)]


@pytest.mark.parametrize(
    "wkt",
    [
        "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))",
        "POLYGON ((0 0, 1 1))",
        "POLYGON ((a b, 1 0, 1 1, 0 0))",
        "POLYGON EMPTY",
        "",
    ],
)
def test_rejects_unsupported_or_malformed_wkt(wkt):
    with pytest.raises(ValueError):
        parse_wkt_polygon(wkt)


@pytest.mark.parametrize(
    "subtype, expected",
    [
        ("no-damage", 1),
        ("minor-damage", 2),
        ("major-damage", 3),
        ("destroyed", 4),
        ("un-classified", IGNORE_INDEX),
        (None, IGNORE_INDEX),
        ("algo-raro", IGNORE_INDEX),
    ],
)
def test_maps_subtype_to_class(subtype, expected):
    assert damage_class(subtype) == expected


def test_load_buildings_uses_pre_geometry_and_post_damage(tmp_path):
    pre, post = _write_pair(
        tmp_path,
        [_feature("a", wkt=SQUARE_WKT), _feature("b", wkt=SQUARE_WKT)],
        [_feature("b", "no-damage", wkt=SHIFTED_WKT), _feature("a", "destroyed", wkt=SHIFTED_WKT)],
    )

    buildings = load_buildings(pre, post)

    assert [damage for _, damage in buildings] == [4, 1]
    assert tuple(buildings[0][0][0]) == (0.0, 0.0)  # geometría de la etiqueta pre, no la desplazada


def test_load_buildings_stores_points_as_compact_arrays(tmp_path):
    pre, post = _write_pair(tmp_path, [_feature("a")], [_feature("a", "destroyed")])

    points, _ = load_buildings(pre, post)[0]

    assert points.dtype == np.float32
    assert points.shape == (5, 2)


def test_load_buildings_corrupt_json_names_the_file(tmp_path):
    pre, post = _write_pair(tmp_path, [_feature("a")], [_feature("a", "destroyed")])
    post.write_text('{"features": ')

    with pytest.raises(ValueError, match="s_post_disaster.json"):
        load_buildings(pre, post)


@pytest.mark.parametrize(
    "content",
    [
        "[]",  # raíz que no es un objeto
        '{"features": []}',  # features no es un objeto
        '{"features": {"xy": {}}}',  # xy no es una lista
        '{"features": {"xy": [1]}}',  # elementos que no son objetos
    ],
)
def test_load_buildings_unexpected_json_shape_names_the_file(tmp_path, content):
    pre, post = _write_pair(tmp_path, [_feature("a")], [_feature("a", "destroyed")])
    post.write_text(content)

    with pytest.raises(ValueError, match="s_post_disaster.json"):
        load_buildings(pre, post)


def test_load_buildings_marks_unclassified_and_unmatched_as_ignore(tmp_path):
    pre, post = _write_pair(
        tmp_path,
        [_feature("a"), _feature("b"), _feature("sin-post")],
        [_feature("a", "un-classified"), _feature("b")],
    )

    assert [damage for _, damage in load_buildings(pre, post)] == [IGNORE_INDEX] * 3


def test_load_buildings_skips_non_buildings_and_bad_geometry(tmp_path, caplog):
    pre, post = _write_pair(
        tmp_path,
        [
            _feature("road", feature_type="road"),
            _feature("multi", wkt="MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))"),
            _feature("ok"),
        ],
        [_feature("road", "no-damage"), _feature("multi", "no-damage"), _feature("ok", "minor-damage")],
    )

    buildings = load_buildings(pre, post)

    assert [damage for _, damage in buildings] == [2]
    assert "s_pre_disaster.json" in caplog.text


def test_load_buildings_missing_file_raises(tmp_path):
    pre = write_label(tmp_path / "s_pre_disaster.json", [])

    with pytest.raises(FileNotFoundError):
        load_buildings(pre, tmp_path / "no_existe.json")


def test_load_buildings_without_features_raises(tmp_path):
    pre = tmp_path / "s_pre_disaster.json"
    pre.write_text(json.dumps({"metadata": {}}))
    post = write_label(tmp_path / "s_post_disaster.json", [])

    with pytest.raises(ValueError):
        load_buildings(pre, post)
