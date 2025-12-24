"""
Training pipeline orchestrator.

This script orchestrates the full training pipeline using the MLApplication class.
It serves as a command-line entry point that consumes the application layer.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.main import MLApplication


def main():
    """Main training pipeline entry point."""
    parser = argparse.ArgumentParser(description="Train ML model")
    parser.add_argument(
        "--config",
        type=str,
        default="config/local.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    try:
        # Initialize application and run training
        app = MLApplication(config_path=args.config)
        model_path = app.train()
        print(f"\n✓ Training completed successfully!")
        print(f"✓ Model saved to: {model_path}")
    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

