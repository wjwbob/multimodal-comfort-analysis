"""Command-line interface for the reusable research pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluation import classification_summary
from .features import extract_window_features


def _features_command(arguments: argparse.Namespace) -> None:
    frame = pd.read_csv(arguments.input)
    features = extract_window_features(
        frame, window_size=arguments.window_size, step_size=arguments.step_size
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(arguments.output, index=False)
    print(f"Wrote {len(features)} window(s) to {arguments.output}")


def _evaluate_command(arguments: argparse.Namespace) -> None:
    frame = pd.read_csv(arguments.input)
    metrics = classification_summary(
        frame[arguments.truth_column], frame[arguments.prediction_column]
    )
    rendered = json.dumps(metrics, indent=2)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote metrics to {arguments.output}")
    else:
        print(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multimodal-comfort",
        description="Extract pose features and evaluate comfort classifiers.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    feature_parser = subparsers.add_parser(
        "features", help="Extract windowed features from MediaPipe pose CSV data."
    )
    feature_parser.add_argument("input", type=Path)
    feature_parser.add_argument("output", type=Path)
    feature_parser.add_argument("--window-size", type=int, default=30)
    feature_parser.add_argument("--step-size", type=int, default=30)
    feature_parser.set_defaults(handler=_features_command)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a CSV containing true and predicted labels."
    )
    evaluate_parser.add_argument("input", type=Path)
    evaluate_parser.add_argument("--truth-column", default="True_Label")
    evaluate_parser.add_argument("--prediction-column", default="Predicted_Label")
    evaluate_parser.add_argument("--output", type=Path)
    evaluate_parser.set_defaults(handler=_evaluate_command)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    arguments.handler(arguments)

