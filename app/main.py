"""
Main application module.

This module contains the core application classes that orchestrate
all ML pipeline operations using the simplified pipeline architecture.
"""

from typing import Dict, Any, Optional
import logging

from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.pipelines.training_pipeline import TrainingPipeline as CoreTrainingPipeline
from src.pipelines.inference_pipeline import InferencePipeline as CoreInferencePipeline


class MLApplication:
    """
    Main ML Application class.
    
    This is the primary entry point that orchestrates all ML operations.
    It provides a unified interface to training and inference pipelines.
    """

    def __init__(
        self,
        config_path: str = "config/local.yaml",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize ML Application.

        Args:
            config_path: Path to configuration YAML file
            logger: Optional logger instance (creates one if not provided)
        """
        self.logger = logger or setup_logger("ml_application")
        self.logger.info(f"Loading configuration from {config_path}")
        self.config = load_config(config_path)
        self.logger.info("Configuration loaded successfully")

        # Initialize pipelines
        self.training_pipeline = CoreTrainingPipeline(self.config, self.logger)
        self.inference_pipeline = CoreInferencePipeline(self.config, self.logger)

    def train(self) -> str:
        """
        Execute the complete training pipeline.

        Returns:
            Path to saved model

        Raises:
            Exception: If training fails
        """
        self.logger.info("Starting training via MLApplication...")
        model_path = self.training_pipeline.run()
        return str(model_path)

    def predict_batch(
        self,
        input_path: str,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run batch predictions.

        Args:
            input_path: Path to input data file
            output_path: Optional path to save predictions

        Returns:
            Dictionary with predictions and metadata
        """
        return self.inference_pipeline.predict_batch(input_path, output_path)

    def predict_realtime(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run real-time prediction.

        Args:
            input_data: Input data as dictionary or JSON string

        Returns:
            Dictionary with prediction and confidence
        """
        return self.inference_pipeline.predict_realtime(input_data)

    def predict_streaming(
        self,
        data_stream: list[Dict[str, Any]]
    ) -> list[Dict[str, Any]]:
        """
        Run predictions on streaming data.

        Args:
            data_stream: List of input dictionaries

        Returns:
            List of prediction dictionaries
        """
        return self.inference_pipeline.predict_streaming(data_stream)

    def get_config(self) -> Dict[str, Any]:
        """
        Get current configuration.

        Returns:
            Configuration dictionary
        """
        return self.config

    def update_config(self, config: Dict[str, Any]) -> None:
        """
        Update configuration.

        Args:
            config: New configuration dictionary
        """
        self.config = config
        self.logger.info("Configuration updated")
        # Reinitialize pipelines with new config
        self.training_pipeline = CoreTrainingPipeline(self.config, self.logger)
        self.inference_pipeline = CoreInferencePipeline(self.config, self.logger)
