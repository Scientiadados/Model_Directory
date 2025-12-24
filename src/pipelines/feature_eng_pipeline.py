"""
Feature Engineering Pipeline.

Manages feature creation and transformation. This pipeline is deterministic
and reproducible, creating identical features from identical inputs.
Handles both training-time and inference-time feature engineering.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd
import logging
import pickle
from sklearn.preprocessing import StandardScaler

from src.utils.logger import setup_logger


class FeatureEngineeringPipeline:
    """
    Feature engineering pipeline for creating and transforming features.
    
    This pipeline is deterministic and reproducible, ensuring identical
    features from identical inputs. Supports both training-time (full dataset
    statistics) and inference-time (single sample) feature engineering.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize feature engineering pipeline.

        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or setup_logger("feature_eng_pipeline")
        self.scaler: Optional[StandardScaler] = None
        self.feature_stats: Dict[str, Any] = {}

    def _validate_input(self, df: pd.DataFrame) -> None:
        """
        Validate input DataFrame.

        Args:
            df: Input DataFrame

        Raises:
            ValueError: If input is invalid
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df)}")

    def _create_features(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        """
        Create features from input data.

        Args:
            df: Input DataFrame
            is_training: Whether this is training-time (can use full dataset stats)

        Returns:
            DataFrame with engineered features
        """
        df = df.copy()

        # Example feature engineering steps (customize as needed)
        # 1. Handle missing values
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        if len(numeric_cols) > 0:
            if is_training:
                # Training: compute statistics from full dataset
                self.feature_stats["medians"] = df[numeric_cols].median().to_dict()
                df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            else:
                # Inference: use pre-computed statistics
                if "medians" in self.feature_stats:
                    df[numeric_cols] = df[numeric_cols].fillna(
                        pd.Series(self.feature_stats["medians"])
                    )

        # 2. Apply scaling if configured
        if self.config.get("features", {}).get("scaling", False):
            if is_training:
                self.scaler = StandardScaler()
                df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
                self.logger.info("Fitted and applied feature scaling")
            else:
                if self.scaler is not None:
                    df[numeric_cols] = self.scaler.transform(df[numeric_cols])
                    self.logger.info("Applied feature scaling")

        # Add your custom feature engineering here
        # e.g., interaction features, polynomial features, etc.

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit feature engineering transformations and transform data.
        Use this for training data.

        Args:
            df: Training DataFrame

        Returns:
            Transformed DataFrame with engineered features

        Raises:
            ValueError: If input is invalid
        """
        self.logger.info("Fitting feature engineering pipeline...")
        self._validate_input(df)
        
        df_transformed = self._create_features(df, is_training=True)
        
        self.logger.info(
            f"Feature engineering completed: {len(df_transformed)} samples, "
            f"{len(df_transformed.columns)} features"
        )
        return df_transformed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using pre-fitted transformations.
        Use this for inference data.

        Args:
            df: Inference DataFrame

        Returns:
            Transformed DataFrame with engineered features

        Raises:
            ValueError: If input is invalid or pipeline not fitted
        """
        self.logger.info("Transforming data with feature engineering pipeline...")
        self._validate_input(df)
        
        if not self.feature_stats and self.scaler is None:
            self.logger.warning(
                "Pipeline not fitted. Attempting to load from artifacts..."
            )
            self._load_artifacts()

        df_transformed = self._create_features(df, is_training=False)
        
        self.logger.info(
            f"Transformation completed: {len(df_transformed)} samples, "
            f"{len(df_transformed.columns)} features"
        )
        return df_transformed

    def save_artifacts(self, output_dir: Path) -> None:
        """
        Save feature engineering artifacts (scaler, statistics).

        Args:
            output_dir: Directory to save artifacts
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        artifacts = {
            "scaler": self.scaler,
            "feature_stats": self.feature_stats,
        }
        
        artifacts_path = output_dir / "feature_eng_artifacts.pkl"
        with open(artifacts_path, "wb") as f:
            pickle.dump(artifacts, f)
        
        self.logger.info(f"Saved feature engineering artifacts to {artifacts_path}")

    def load_artifacts(self, artifacts_dir: Path) -> None:
        """
        Load feature engineering artifacts.

        Args:
            artifacts_dir: Directory containing artifacts

        Raises:
            FileNotFoundError: If artifacts not found
        """
        artifacts_path = artifacts_dir / "feature_eng_artifacts.pkl"
        
        if not artifacts_path.exists():
            raise FileNotFoundError(f"Artifacts not found: {artifacts_path}")
        
        with open(artifacts_path, "rb") as f:
            artifacts = pickle.load(f)
        
        self.scaler = artifacts.get("scaler")
        self.feature_stats = artifacts.get("feature_stats", {})
        
        self.logger.info(f"Loaded feature engineering artifacts from {artifacts_path}")

    def _load_artifacts(self) -> None:
        """Internal method to load artifacts from config path."""
        artifacts_dir = Path(self.config.get("data", {}).get("features_dir", "data/03-features"))
        try:
            self.load_artifacts(artifacts_dir)
        except FileNotFoundError:
            self.logger.warning("Could not load artifacts. Using defaults.")

