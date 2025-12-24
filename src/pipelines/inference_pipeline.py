"""
Inference Pipeline.

Handles prediction workflows with validation, error handling, and support
for both batch and streaming inference patterns. Provides confidence estimates
and graceful handling of edge cases.
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import pickle
import json
import logging

from src.utils.logger import setup_logger
from src.pipelines.feature_eng_pipeline import FeatureEngineeringPipeline


class InferencePipeline:
    """
    Inference pipeline for batch and real-time predictions.
    
    Handles input validation, feature engineering, prediction, and
    confidence estimation with proper error handling.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize inference pipeline.

        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        self.config = config
        self.logger = logger or setup_logger("inference_pipeline")
        self.feature_pipeline = FeatureEngineeringPipeline(config, self.logger)
        self.model = None
        self._model_loaded = False

    def _load_model(self) -> None:
        """
        Load trained model.

        Raises:
            FileNotFoundError: If model not found
        """
        if self._model_loaded and self.model is not None:
            return

        model_path = Path("models") / f"{self.config['model']['name']}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Please train a model first using TrainingPipeline."
            )

        try:
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            self._model_loaded = True
            self.logger.info(f"Loaded model from {model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}") from e

    def _load_feature_artifacts(self) -> None:
        """Load feature engineering artifacts for inference."""
        try:
            features_dir = Path(self.config["data"]["features_dir"])
            self.feature_pipeline.load_artifacts(features_dir)
        except FileNotFoundError:
            self.logger.warning(
                "Feature engineering artifacts not found. "
                "Inference may not match training feature engineering."
            )

    def _validate_input(self, df: pd.DataFrame) -> None:
        """
        Validate input data for prediction.

        Args:
            df: Input DataFrame

        Raises:
            ValueError: If input is invalid
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")

        # Check for required columns (customize based on your model)
        # This is a placeholder - implement based on your actual requirements
        if len(df.columns) == 0:
            raise ValueError("Input DataFrame has no columns")

    def _handle_missing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing features gracefully.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with missing features handled
        """
        # Fill missing values with defaults (customize as needed)
        df = df.copy()
        numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
        
        if len(numeric_cols) > 0:
            # Use median or 0 as default
            df[numeric_cols] = df[numeric_cols].fillna(0)
        
        return df

    def _predict_with_confidence(
        self,
        X: pd.DataFrame
    ) -> tuple[List[Any], Optional[List[float]]]:
        """
        Make predictions with confidence estimates if available.

        Args:
            X: Features DataFrame

        Returns:
            Tuple of (predictions, confidence_scores)
        """
        self._load_model()
        
        predictions = self.model.predict(X)
        
        # Try to get prediction probabilities/confidence
        confidence = None
        if hasattr(self.model, "predict_proba"):
            try:
                proba = self.model.predict_proba(X)
                # Use max probability as confidence
                confidence = proba.max(axis=1).tolist()
            except Exception as e:
                self.logger.warning(f"Could not compute confidence scores: {e}")

        return predictions.tolist(), confidence

    def predict_batch(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None
    ) -> Dict[str, Any]:
        """
        Run batch predictions on input data file.

        Args:
            input_path: Path to input data file (CSV or Parquet)
            output_path: Optional path to save predictions

        Returns:
            Dictionary with predictions and metadata

        Raises:
            FileNotFoundError: If input file not found
            ValueError: If input is invalid
        """
        self.logger.info(f"Running batch prediction on {input_path}")

        # Load and validate input
        input_file = Path(input_path)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        try:
            if input_file.suffix == ".csv":
                df = pd.read_csv(input_file)
            elif input_file.suffix == ".parquet":
                df = pd.read_parquet(input_file)
            else:
                raise ValueError(f"Unsupported file format: {input_file.suffix}")
        except Exception as e:
            raise ValueError(f"Failed to load input file: {e}") from e

        self._validate_input(df)
        self.logger.info(f"Loaded {len(df)} samples for prediction")

        # Load feature artifacts
        self._load_feature_artifacts()

        # Handle missing features
        df = self._handle_missing_features(df)

        # Apply feature engineering
        df_features = self.feature_pipeline.transform(df)

        # Make predictions
        predictions, confidence = self._predict_with_confidence(df_features)

        # Prepare results
        results = {
            "predictions": predictions,
            "confidence": confidence,
            "num_samples": len(df),
        }

        # Save if output path provided
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            results_df = pd.DataFrame({
                "predictions": predictions,
            })
            if confidence:
                results_df["confidence"] = confidence
            
            results_df.to_csv(output_file, index=False)
            self.logger.info(f"Predictions saved to {output_file}")

        self.logger.info(f"Generated {len(predictions)} predictions")
        return results

    def predict_realtime(
        self,
        input_data: Union[str, dict]
    ) -> Dict[str, Any]:
        """
        Run real-time prediction on single sample.

        Args:
            input_data: Input data as JSON string or dictionary

        Returns:
            Dictionary with prediction and confidence

        Raises:
            ValueError: If input is invalid
        """
        self.logger.info("Running real-time prediction")

        # Parse input
        if isinstance(input_data, str):
            try:
                data = json.loads(input_data)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON input: {e}") from e
        else:
            data = input_data

        if not isinstance(data, dict):
            raise ValueError(f"Expected dict or JSON string, got {type(input_data)}")

        # Convert to DataFrame
        try:
            df = pd.DataFrame([data])
        except Exception as e:
            raise ValueError(f"Failed to convert input to DataFrame: {e}") from e

        self._validate_input(df)

        # Load feature artifacts
        self._load_feature_artifacts()

        # Handle missing features
        df = self._handle_missing_features(df)

        # Apply feature engineering
        df_features = self.feature_pipeline.transform(df)

        # Make prediction
        predictions, confidence = self._predict_with_confidence(df_features)

        result = {
            "prediction": predictions[0] if predictions else None,
            "confidence": confidence[0] if confidence else None,
        }

        self.logger.info(f"Prediction: {result['prediction']}")
        return result

    def predict_streaming(
        self,
        data_stream: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Run predictions on streaming data.

        Args:
            data_stream: List of input dictionaries

        Returns:
            List of prediction dictionaries
        """
        self.logger.info(f"Running streaming prediction on {len(data_stream)} samples")

        # Load feature artifacts once
        self._load_feature_artifacts()

        results = []
        for i, data in enumerate(data_stream):
            try:
                result = self.predict_realtime(data)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to predict sample {i}: {e}")
                # Graceful degradation: return None prediction
                results.append({
                    "prediction": None,
                    "confidence": None,
                    "error": str(e)
                })

        self.logger.info(f"Completed streaming prediction: {len(results)} results")
        return results

