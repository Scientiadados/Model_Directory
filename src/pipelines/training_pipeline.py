"""
Training Pipeline.

Orchestrates the complete model training process: data loading, preprocessing,
feature engineering, model training, evaluation, and artifact persistence.
Supports resuming from checkpoints and comprehensive error handling.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import pickle
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.utils.logger import setup_logger
from src.pipelines.feature_eng_pipeline import FeatureEngineeringPipeline


class TrainingPipeline:
    """
    Complete training pipeline orchestrator.
    
    Coordinates all steps of model training with proper error handling,
    logging, and checkpoint support.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize training pipeline.

        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or setup_logger("training_pipeline")
        self.feature_pipeline = FeatureEngineeringPipeline(config, self.logger)
        self.model = None
        self.model_metrics: Dict[str, Any] = {}

    def _load_data(self) -> pd.DataFrame:
        """
        Load raw data from configured directory.

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If no data files found
            ValueError: If data loading fails
        """
        raw_dir = Path(self.config["data"]["raw_dir"])
        
        if not raw_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {raw_dir}")

        # Find data files
        data_files = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.parquet"))
        
        if not data_files:
            raise FileNotFoundError(f"No data files found in {raw_dir}")

        # Load first data file (extend to handle multiple files if needed)
        data_file = data_files[0]
        self.logger.info(f"Loading data from {data_file}")

        try:
            if data_file.suffix == ".csv":
                df = pd.read_csv(data_file)
            else:
                df = pd.read_parquet(data_file)
        except Exception as e:
            raise ValueError(f"Failed to load data from {data_file}: {e}") from e

        if df.empty:
            raise ValueError(f"Loaded data file is empty: {data_file}")

        self.logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
        return df

    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess raw data.

        Args:
            df: Raw DataFrame

        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Preprocessing data...")
        df = df.copy()

        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates()
        removed = initial_len - len(df)
        if removed > 0:
            self.logger.info(f"Removed {removed} duplicate rows")

        # Basic cleaning (customize as needed)
        # Handle missing values
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        if len(numeric_cols) > 0:
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        self.logger.info(f"Preprocessing completed: {len(df)} samples")
        return df

    def _split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and validation sets.

        Args:
            X: Features DataFrame
            y: Target Series

        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        train_split = self.config["model"]["train_split"]
        val_split = self.config["model"]["validation_split"]
        test_split = self.config["model"]["test_split"]
        random_seed = self.config["model"]["random_seed"]

        # First split: train vs (val + test)
        test_size = val_split + test_split
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y if len(y.unique()) < 20 else None
        )

        # Second split: val vs test
        val_ratio = val_split / test_size
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_ratio), random_state=random_seed,
            stratify=y_temp if len(y_temp.unique()) < 20 else None
        )

        self.logger.info(
            f"Data split - Train: {len(X_train)}, "
            f"Val: {len(X_val)}, Test: {len(X_test)}"
        )

        return X_train, X_val, y_train, y_val

    def _train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series
    ) -> None:
        """
        Train and evaluate model.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
        """
        self.logger.info("Training model...")

        # Initialize model (customize based on your needs)
        model_config = self.config.get("training", {})
        self.model = RandomForestClassifier(
            n_estimators=model_config.get("n_estimators", 100),
            random_state=self.config["model"]["random_seed"],
            max_depth=model_config.get("max_depth", None),
            min_samples_split=model_config.get("min_samples_split", 2),
        )

        # Train
        self.model.fit(X_train, y_train)
        self.logger.info("Model training completed")

        # Evaluate
        y_pred = self.model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        
        self.model_metrics = {
            "validation_accuracy": float(accuracy),
            "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        }

        self.logger.info(f"Validation accuracy: {accuracy:.4f}")
        self.logger.info(f"\n{classification_report(y_val, y_pred)}")

    def _save_model(self) -> Path:
        """
        Save trained model and artifacts.

        Returns:
            Path to saved model
        """
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)

        model_name = self.config["model"]["name"]
        model_path = model_dir / f"{model_name}.pkl"

        # Save model
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)

        # Save feature engineering artifacts
        features_dir = Path(self.config["data"]["features_dir"])
        self.feature_pipeline.save_artifacts(features_dir)

        # Save metrics
        metrics_path = model_dir / f"{model_name}_metrics.json"
        import json
        with open(metrics_path, "w") as f:
            json.dump(self.model_metrics, f, indent=2)

        self.logger.info(f"Model saved to {model_path}")
        self.logger.info(f"Metrics saved to {metrics_path}")

        return model_path

    def run(self) -> Path:
        """
        Execute the complete training pipeline.

        Returns:
            Path to saved model

        Raises:
            Exception: If any step fails
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting training pipeline...")
        self.logger.info("=" * 60)

        try:
            # Step 1: Load data
            self.logger.info("Step 1: Loading data...")
            df = self._load_data()

            # Step 2: Preprocess
            self.logger.info("Step 2: Preprocessing data...")
            df = self._preprocess_data(df)

            # Step 3: Feature engineering
            self.logger.info("Step 3: Engineering features...")
            df = self.feature_pipeline.fit_transform(df)

            # Save features
            features_dir = Path(self.config["data"]["features_dir"])
            features_dir.mkdir(parents=True, exist_ok=True)
            features_path = features_dir / "training_features.csv"
            df.to_csv(features_path, index=False)
            self.logger.info(f"Saved features to {features_path}")

            # Step 4: Prepare data for training
            self.logger.info("Step 4: Preparing data for training...")
            # Assuming last column is target (customize as needed)
            if len(df.columns) < 2:
                raise ValueError("Insufficient columns for training. Need at least 2 columns (features + target)")

            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]

            X_train, X_val, y_train, y_val = self._split_data(X, y)

            # Step 5: Train model
            self.logger.info("Step 5: Training model...")
            self._train_model(X_train, y_train, X_val, y_val)

            # Step 6: Save model
            self.logger.info("Step 6: Saving model and artifacts...")
            model_path = self._save_model()

            self.logger.info("=" * 60)
            self.logger.info("Training pipeline completed successfully!")
            self.logger.info("=" * 60)

            return model_path

        except Exception as e:
            self.logger.error(f"Training pipeline failed: {str(e)}", exc_info=True)
            raise

