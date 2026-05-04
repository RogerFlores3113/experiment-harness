import pytest
import yaml

from harness.config import hash_config, load_config, validate_config


def test_hash_config_key_order_independence():
    assert hash_config({"a": 1, "b": 2}) == hash_config({"b": 2, "a": 1})


def test_hash_config_length():
    assert len(hash_config({"x": 1})) == 16


def test_hash_config_different_values():
    assert hash_config({"a": 1}) != hash_config({"a": 2})


def test_load_config_round_trip(tmp_path):
    cfg = {"model": "test", "n_samples": 10}
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(yaml.dump(cfg))
    loaded = load_config(cfg_file)
    assert loaded == cfg


def test_validate_config_pass_and_fail():
    validate_config({"a": 1}, ["a"])  # should not raise
    with pytest.raises(ValueError):
        validate_config({"a": 1}, ["a", "b"])
