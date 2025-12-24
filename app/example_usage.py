"""
Example usage of the MLApplication class.

This file demonstrates how to use the application layer
programmatically (not just via command line).
"""

from app.main import MLApplication
from src.utils.config import load_config
from src.pipelines.training_pipeline import TrainingPipeline
from src.pipelines.inference_pipeline import InferencePipeline


def example_full_training():
    """Example: Run complete training pipeline via MLApplication."""
    # Initialize application
    app = MLApplication(config_path="config/local.yaml")

    # Run training - this orchestrates everything
    model_path = app.train()
    print(f"Model saved to: {model_path}")


def example_direct_pipeline_training():
    """Example: Use TrainingPipeline directly."""
    config = load_config("config/local.yaml")
    pipeline = TrainingPipeline(config)

    # Run complete training pipeline
    model_path = pipeline.run()
    print(f"Model saved to: {model_path}")


def example_batch_inference():
    """Example: Run batch predictions."""
    app = MLApplication(config_path="config/local.yaml")

    # Batch prediction
    result = app.predict_batch(
        input_path="data/03-features/test.csv",
        output_path="data/04-predictions/predictions.csv"
    )
    print(f"Generated {result['num_samples']} predictions")
    if result.get('confidence'):
        print(f"Average confidence: {sum(result['confidence']) / len(result['confidence']):.4f}")


def example_realtime_inference():
    """Example: Run real-time prediction."""
    app = MLApplication(config_path="config/local.yaml")

    # Real-time prediction with dictionary
    input_data = {"feature1": 1.0, "feature2": 2.0, "feature3": 3.0}
    result = app.predict_realtime(input_data)
    print(f"Prediction: {result['prediction']}")
    if result.get('confidence'):
        print(f"Confidence: {result['confidence']:.4f}")


def example_streaming_inference():
    """Example: Run streaming predictions."""
    app = MLApplication(config_path="config/local.yaml")

    # Streaming prediction
    data_stream = [
        {"feature1": 1.0, "feature2": 2.0},
        {"feature1": 2.0, "feature2": 3.0},
        {"feature1": 3.0, "feature2": 4.0},
    ]
    results = app.predict_streaming(data_stream)
    print(f"Generated {len(results)} predictions")
    for i, result in enumerate(results):
        print(f"  Sample {i}: {result['prediction']}")


def example_direct_inference_pipeline():
    """Example: Use InferencePipeline directly."""
    config = load_config("config/local.yaml")
    pipeline = InferencePipeline(config)

    # Batch inference
    result = pipeline.predict_batch(
        input_path="data/03-features/test.csv",
        output_path="data/04-predictions/predictions.csv"
    )
    print(f"Predictions: {result['predictions'][:5]}...")  # First 5


if __name__ == "__main__":
    print("Example: Full Training Pipeline")
    print("-" * 50)
    # Uncomment to run:
    # example_full_training()

    print("\nExample: Batch Inference")
    print("-" * 50)
    # Uncomment to run:
    # example_batch_inference()

    print("\nExample: Real-time Inference")
    print("-" * 50)
    # Uncomment to run:
    # example_realtime_inference()

    print("\nExample: Streaming Inference")
    print("-" * 50)
    # Uncomment to run:
    # example_streaming_inference()
