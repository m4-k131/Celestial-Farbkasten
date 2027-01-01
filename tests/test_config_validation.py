import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest

import combiner
import extract_png_from_fits as extract
from paths import CONFIG_DIR


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_extract_checks_all_fits_paths_before_alignment(tmp_path):
    first = tmp_path / "first.fits"
    first.touch()
    params = {"fits_indices": [1], "processing_params": [str(CONFIG_DIR / "extract" / "__default_extract_simple.json")]}
    config = write_json(tmp_path / "extract.json", {"fits_files": {str(first): params, str(tmp_path / "missing.fits"): params}})

    with patch.object(extract, "setup_alignment_reference") as align:
        with pytest.raises(ValueError, match="missing.fits"):
            extract.main(config)
        align.assert_not_called()


@pytest.mark.parametrize("grid", [{"percentile_black": [101]}, "bad-grid.json", "missing-grid.json"])
def test_extract_checks_inline_and_external_grids_before_loading(tmp_path, monkeypatch, grid):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.fits").touch()
    write_json(tmp_path / "bad-grid.json", {})
    params = {"fits_indices": [1], "processing_params": [grid]}
    config = write_json(tmp_path / "extract.json", {"fits_files": {"a.fits": params}})

    with patch.object(extract, "load_fits_data") as load:
        with pytest.raises(ValueError, match=grid if isinstance(grid, str) else "processing_params"):
            extract.main(config, no_matching=True, outdir=str(tmp_path / "out"))
        load.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_extract_resolves_valid_parameter_files_before_alignment(tmp_path):
    fits_path = tmp_path / "source.fits"
    fits_path.touch()
    grid_path = CONFIG_DIR / "extract" / "__default_extract_simple.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    params = {"fits_indices": [1], "processing_params": [grid, str(grid_path)]}
    config = write_json(tmp_path / "extract.json", {"fits_files": {str(fits_path): params}})

    with patch.object(extract, "process_dictionary_wcs") as process:
        extract.main(config)
        validated = process.call_args.args[0]
        assert validated["fits_files"][str(fits_path)]["processing_params"] == [grid, grid]


@pytest.mark.parametrize("last_layer", [{"path": "missing.png", "color": "red"}, {"path": "first.png", "color": [1, 2]}, {"path": "folder", "color": "red"}])
def test_combine_checks_nested_configs_before_reading_first_image(tmp_path, monkeypatch, last_layer):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "first.png").touch()
    (tmp_path / "folder").mkdir()
    write_json(tmp_path / "child.json", {"images": [last_layer]})
    layers = [{"path": "first.png", "color": [0, 0, 255]}, {"images": [{"path": "child.json"}]}]
    config = write_json(tmp_path / "combine.json", {"images": layers})

    with patch.object(cv2, "imread") as read:
        with pytest.raises(ValueError, match="child.json"):
            combiner.main(config, outdir=str(tmp_path / "out"))
        read.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_combine_rejects_circular_references(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = write_json(tmp_path / "a.json", {"images": [{"path": "b.json"}]})
    write_json(tmp_path / "b.json", {"images": [{"path": "./a.json"}]})
    with pytest.raises(ValueError, match="a.json"):
        combiner.combine_from_json(config)


def test_combine_reports_malformed_nested_json(tmp_path):
    child = tmp_path / "broken.json"
    child.write_text("{", encoding="utf-8")
    config = write_json(tmp_path / "combine.json", {"images": [{"path": str(child)}]})
    with pytest.raises(ValueError, match="broken.json"):
        combiner.combine_from_json(config)


def test_combine_can_reuse_nested_config_with_layer_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cv2.imwrite("white.png", np.full((2, 2), 255, dtype=np.uint8))
    write_json(tmp_path / "child.json", {"images": [{"path": "white.png", "color": [80, 40, 20]}]})
    config = write_json(tmp_path / "combine.json", {"images": [{"path": "child.json"}, {"path": "child.json", "factor": 2, "alpha": 0.5}]})

    image, _ = combiner.combine_from_json(config)
    np.testing.assert_array_equal(image[0, 0], [120, 60, 30])
