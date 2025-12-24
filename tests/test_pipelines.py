"""Tests for pipeline modules."""

import pytest
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from src.pipelines.feature_eng_pipeline import FeatureEngineeringPipeline
from src.pipelines.training_pipeline import TrainingPipeline
from src.pipelines.inference_pipeline import InferencePipeline
from src.utils.config import load_config


def test_feature_eng_pipeline_fit_transform():
    """Test feature engineering pipeline fit_transform."""
    config = load_config("config/local.yaml")
    pipeline = FeatureEngineeringPipeline(config)

    # Create sample data
    df = pd.DataFrame({
        "feature1": [1, 2, 3, None, 5],
        "feature2": [10, 20, 30, 40, 50],
        "target": [0, 1, 0, 1, 1]
    })

    # Fit and transform
    df_transformed = pipeline.fit_transform(df)
    
    assert len(df_transformed) == len(df)
    assert not df_transformed.isna().any().any()


def test_feature_eng_pipeline_artifacts(tmp_path):
    """Test saving and loading feature engineering artifacts."""
    config = load_config("config/local.yaml")
    pipeline = FeatureEngineeringPipeline(config)

    # Create and fit on data
    df = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50],
    })
    pipeline.fit_transform(df)

    # Save artifacts
    pipeline.save_artifacts(tmp_path)

    # Create new pipeline and load artifacts
    pipeline2 = FeatureEngineeringPipeline(config)
    pipeline2.load_artifacts(tmp_path)

    assert pipeline2.scaler is not None or pipeline2.feature_stats


def test_training_pipeline_initialization():
    """Test TrainingPipeline initialization."""
    config = load_config("config/local.yaml")
    pipeline = TrainingPipeline(config)
    
    assert pipeline.config == config
    assert pipeline.feature_pipeline is not None
    assert pipeline.model is None  # Not trained yet


def test_inference_pipeline_initialization():
    """Test InferencePipeline initialization."""
    config = load_config("config/local.yaml")
    pipeline = InferencePipeline(config)
    
    assert pipeline.config == config
    assert pipeline.feature_pipeline is not None
    assert not pipeline._model_loaded


def test_inference_pipeline_validate_input():
    """Test input validation in inference pipeline."""
    config = load_config("config/local.yaml")
    pipeline = InferencePipeline(config)

    # Empty DataFrame should raise error
    with pytest.raises(ValueError):
        pipeline._validate_input(pd.DataFrame())

    # Valid DataFrame should pass
    df = pd.DataFrame({"feature1": [1], "feature2": [2]})
    pipeline._validate_input(df)  # Should not raise


def test_inference_pipeline_handle_missing_features():
    """Test missing feature handling."""
    config = load_config("config/local.yaml")
    pipeline = InferencePipeline(config)

    df = pd.DataFrame({
        "feature1": [1, None, 3],
        "feature2": [10, 20, None],
    })

    df_handled = pipeline._handle_missing_features(df)
    assert not df_handled.isna().any().any()

