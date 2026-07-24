import numpy as np
import pandas as pd
import pytest

from multimodal_comfort.evaluation import (
    classification_summary,
    comfort_label,
    paired_t_test,
    participant_metrics,
)


def test_comfort_label_boundaries() -> None:
    assert comfort_label(44.9) == 1
    assert comfort_label(45) == 2
    assert comfort_label(70) == 2
    assert comfort_label(70.1) == 3


def test_classification_summary() -> None:
    metrics = classification_summary([1, 2, 3], [1, 2, 2])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert set(metrics) == {
        "accuracy",
        "f1_macro",
        "f1_class_1",
        "f1_class_2",
        "f1_class_3",
    }


def test_participant_metrics_groups_independently() -> None:
    frame = pd.DataFrame(
        {
            "Participant_ID": [1, 1, 2, 2],
            "True_Label": [1, 2, 1, 2],
            "Predicted_Label": [1, 2, 2, 2],
        }
    )
    result = participant_metrics(frame)
    assert result.loc[result["Participant_ID"] == 1, "accuracy"].iloc[0] == 1.0


def test_paired_t_test_requires_two_pairs() -> None:
    with pytest.raises(ValueError, match="At least two"):
        paired_t_test(pd.Series([1.0]), pd.Series([0.5]))


def test_paired_t_test_reports_expected_fields() -> None:
    result = paired_t_test(
        pd.Series([0.8, 0.7, 0.9]), pd.Series([0.6, 0.55, 0.65])
    )
    assert set(result) == {"t", "p", "degrees_of_freedom", "cohens_dz"}
    assert np.isfinite(result["cohens_dz"])
