import numpy as np
import pandas as pd
import pytest

from multimodal_comfort.features import (
    LANDMARKS,
    calculate_kinematics,
    extract_window_features,
    normalize_pose,
    prepare_pose_frame,
)


def pose_frame(frames: int = 12) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {"timestamp_ms": np.arange(frames) * 100.0}
    bases = {
        0: (0.0, 1.8, 0.0),
        11: (-0.3, 1.4, 0.0),
        12: (0.3, 1.4, 0.0),
        13: (-0.5, 1.1, 0.0),
        14: (0.5, 1.1, 0.0),
        15: (-0.7, 0.8, 0.0),
        16: (0.7, 0.8, 0.0),
        23: (-0.2, 0.7, 0.0),
        24: (0.2, 0.7, 0.0),
    }
    for landmark in LANDMARKS:
        for axis, base in zip(("x", "y", "z"), bases[landmark], strict=True):
            data[f"landmark_{landmark}_{axis}"] = (
                np.full(frames, base) + np.arange(frames) * 0.001
            )
    return pd.DataFrame(data)


def test_prepare_pose_frame_accepts_mediapipe_names() -> None:
    prepared = prepare_pose_frame(pose_frame())
    assert "timestamp" in prepared
    assert "pose_11_x" in prepared


def test_normalization_centers_hip_midpoint() -> None:
    prepared = prepare_pose_frame(pose_frame())
    normalized = normalize_pose(prepared)
    hip_midpoint_x = (normalized["pose_23_x"] + normalized["pose_24_x"]) / 2
    assert np.allclose(hip_midpoint_x, 0.0)


def test_kinematics_rejects_duplicate_timestamps() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        calculate_kinematics(np.arange(4), np.array([0, 100, 100, 300]))


def test_extract_window_features_returns_complete_windows() -> None:
    features = extract_window_features(pose_frame(), window_size=6, step_size=3)
    assert len(features) == 3
    assert "distance__hands_distance__mean" in features
    assert "pose_15_x__velocity__std" in features
