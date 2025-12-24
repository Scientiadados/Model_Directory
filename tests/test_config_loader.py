"""Tests for configuration loader."""

import pytest
from pathlib import Path
from src.utils.config import load_config


def test_load_config_exists():
    """Test loading existing configuration file."""
    config_path = "config/local.yaml"
    config = load_config(config_path)

    assert config is not None
    assert "environment" in config
    assert "data" in config
    assert "model" in config


def test_load_config_not_exists():
    """Test loading non-existent configuration file."""
    with pytest.raises(FileNotFoundError):
        load_config("config/nonexistent.yaml")

