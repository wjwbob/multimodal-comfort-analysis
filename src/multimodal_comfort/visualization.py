"""Publication-friendly confusion-matrix visualization."""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix


def plot_confusion_matrices(
    experiments: Mapping[str, pd.DataFrame],
    output_path: str | Path,
    truth_column: str = "True_Label",
    prediction_column: str = "Predicted_Label",
    labels: tuple[int, ...] = (1, 2, 3),
    columns: int = 3,
) -> Path:
    """Plot normalized confusion matrices for one or more named experiments."""
    if not experiments:
        raise ValueError("At least one experiment is required.")
    rows = ceil(len(experiments) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5.4 * columns, 5 * rows))
    axes_list = [axes] if len(experiments) == 1 else list(axes.flat)

    for axis, (name, frame) in zip(
        axes_list, experiments.items(), strict=False
    ):
        matrix = confusion_matrix(
            frame[truth_column],
            frame[prediction_column],
            labels=list(labels),
            normalize="true",
        )
        accuracy = accuracy_score(frame[truth_column], frame[prediction_column])
        display = ConfusionMatrixDisplay(matrix, display_labels=list(labels))
        display.plot(ax=axis, cmap="Blues", colorbar=False, values_format=".2f")
        axis.set_title(f"{name}\nAccuracy: {accuracy:.1%}", fontweight="bold")

    for axis in axes_list[len(experiments) :]:
        axis.set_visible(False)
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return destination
