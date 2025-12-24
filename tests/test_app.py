"""Tests for application layer."""

import pytest
from pathlib import Path
from app.main import MLApplication
from src.utils.config import load_config


def test_ml_application_initialization():
    """Test MLApplication initialization."""
    app = MLApplication(config_path="config/local.yaml")
    assert app.config is not None
    assert app.training_pipeline is not None
    assert app.inference_pipeline is not None


def test_ml_application_get_config():
    """Test getting configuration."""
    app = MLApplication(config_path="config/local.yaml")
    config = app.get_config()
    assert "environment" in config
    assert "data" in config
    assert "model" in config


def test_ml_application_update_config():
    """Test updating configuration."""
    app = MLApplication(config_path="config/local.yaml")
    original_config = app.get_config()
    
    new_config = original_config.copy()
    new_config["environment"] = "test"
    app.update_config(new_config)
    
    assert app.get_config()["environment"] == "test"


def test_ml_application_methods_exist():
    """Test that MLApplication has all required methods."""
    app = MLApplication(config_path="config/local.yaml")
    
    assert hasattr(app, "train")
    assert hasattr(app, "predict_batch")
    assert hasattr(app, "predict_realtime")
    assert hasattr(app, "predict_streaming")
    assert hasattr(app, "get_config")
    assert hasattr(app, "update_config")
    
    assert callable(app.train)
    assert callable(app.predict_batch)
    assert callable(app.predict_realtime)
    assert callable(app.predict_streaming)
    assert callable(app.get_config)
    assert callable(app.update_config)
