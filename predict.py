#!/usr/bin/env python3
"""CLI tool to predict country flags using flag_model.keras."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.predictor import DEFAULT_LABELS_PATH, DEFAULT_MODEL_PATH, FlagPredictor

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the country of one or more flag images."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        type=Path,
        help="Image file(s) or directory containing images.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to Keras model file (default: flag_model.keras).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Path to labels JSON file (default: labels.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top predictions to show per image (default: 3).",
    )
    return parser.parse_args()


def collect_images(targets: list[Path]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        if target.is_dir():
            for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(child)
        elif target.is_file():
            files.append(target)
        else:
            print(f"Warning: '{target}' not found, skipping.", file=sys.stderr)
    return files


def main() -> int:
    args = parse_args()
    images = collect_images(args.targets)
    if not images:
        print("Error: No valid image files found to classify.", file=sys.stderr)
        return 1

    predictor = FlagPredictor(model_path=args.model, labels_path=args.labels)

    for img_path in images:
        try:
            results = predictor.predict_path(img_path, top_k=args.top_k)
        except Exception as exc:  # noqa: BLE001
            print(f"\n{img_path}: ERROR ({exc})", file=sys.stderr)
            continue

        top = results[0]
        print(f"\n{img_path} -> {top['country']} ({top['confidence'] * 100:.2f}%)")
        for rank, item in enumerate(results, start=1):
            print(f"  {rank}. {item['country']:<16} {item['confidence'] * 100:6.2f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
