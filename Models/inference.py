"""
Inference script for batch or real-time predictions.

Usage:
    Batch: python Models/inference.py --mode batch --input data/03-features/test.csv
    Real-time: python Models/inference.py --mode realtime --input '{"feature1": 1, "feature2": 2}'

This script uses the MLApplication class from the app layer.
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.main import MLApplication


def main():
    """Main inference pipeline entry point."""
    parser = argparse.ArgumentParser(description="Run model inference")
    parser.add_argument(
        "--config",
        type=str,
        default="config/local.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["batch", "realtime"],
        default="batch",
        help="Inference mode: batch or realtime",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input data file (batch) or JSON string/dict (realtime)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output predictions file (optional, batch mode only)",
    )
    args = parser.parse_args()

    try:
        # Initialize application
        app = MLApplication(config_path=args.config)

        # Run inference based on mode
        if args.mode == "batch":
            result = app.predict_batch(args.input, args.output)
            print(f"\n✓ Batch inference completed!")
            print(f"✓ Generated {result['num_samples']} predictions")
            if args.output:
                print(f"✓ Predictions saved to: {args.output}")
            else:
                print(f"\nPredictions: {result['predictions'][:5]}...")  # Show first 5
        else:
            # Try to parse as JSON if string
            if isinstance(args.input, str) and args.input.startswith("{"):
                input_data = json.loads(args.input)
            else:
                input_data = args.input
            
            result = app.predict_realtime(input_data)
            print(f"\n✓ Real-time inference completed!")
            print(f"✓ Prediction: {result['prediction']}")
            if result.get('confidence'):
                print(f"✓ Confidence: {result['confidence']:.4f}")
    except Exception as e:
        print(f"\n✗ Inference failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

