"""Command-line entry point for image deepfake screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .detector import ImageDeepfakeDetector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze an image for deepfake risk signals.")
    parser.add_argument("image", type=Path, help="Path to a JPG, PNG, or WEBP image")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = ImageDeepfakeDetector().analyze_path(args.image)
    payload = {
        "label": result.label,
        "score": result.score,
        "percentage": result.percentage,
        "confidence": result.confidence,
        "features": result.features,
        "explanations": result.explanations,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Prediction: {result.label}")
    print(f"Risk score: {result.percentage}%")
    print(f"Confidence: {result.confidence}")
    print("Top signals:")
    for explanation in result.explanations:
        print(f"- {explanation}")


if __name__ == "__main__":
    main()
