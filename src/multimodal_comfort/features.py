"""Windowed geometric and kinematic features from MediaPipe pose landmarks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

LANDMARKS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
AXES = ("x", "y", "z")
SUMMARY_STATS = ("max", "min", "mean", "std", "median")


def euclidean_distance(
    x1: np.ndarray | float,
    y1: np.ndarray | float,
    z1: np.ndarray | float,
    x2: np.ndarray | float,
    y2: np.ndarray | float,
    z2: np.ndarray | float,
) -> np.ndarray | float:
    """Return Euclidean distance between corresponding 3-D points."""
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def _pose_columns(landmarks: Iterable[int] = LANDMARKS) -> list[str]:
    return [f"pose_{landmark}_{axis}" for landmark in landmarks for axis in AXES]


def prepare_pose_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardize landmark names and validate the columns used by the pipeline."""
    prepared = frame.copy()
    prepared.columns = [
        column.replace("landmark_", "pose_", 1)
        if column.startswith("landmark_")
        else column
        for column in prepared.columns
    ]
    if "timestamp" not in prepared and "timestamp_ms" in prepared:
        prepared = prepared.rename(columns={"timestamp_ms": "timestamp"})

    required = ["timestamp", *_pose_columns()]
    missing = [column for column in required if column not in prepared]
    if missing:
        preview = ", ".join(missing[:6])
        suffix = "..." if len(missing) > 6 else ""
        raise ValueError(f"Missing required pose columns: {preview}{suffix}")

    prepared[required] = prepared[required].apply(pd.to_numeric, errors="coerce")
    prepared = prepared.dropna(subset=required).reset_index(drop=True)
    if len(prepared) < 4:
        raise ValueError("At least four complete frames are required to calculate jerk.")
    return prepared


def normalize_pose(frame: pd.DataFrame) -> pd.DataFrame:
    """Center each frame at the hips and scale it by shoulder width."""
    normalized = frame.copy()
    left_shoulder = frame[["pose_11_x", "pose_11_y", "pose_11_z"]].to_numpy()
    right_shoulder = frame[["pose_12_x", "pose_12_y", "pose_12_z"]].to_numpy()
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1)
    if np.any(shoulder_width <= np.finfo(float).eps):
        raise ValueError("Shoulder width must be non-zero in every frame.")

    hip_center = np.column_stack(
        [
            (frame[f"pose_23_{axis}"] + frame[f"pose_24_{axis}"]) / 2
            for axis in AXES
        ]
    )
    for landmark in LANDMARKS:
        points = frame[
            [f"pose_{landmark}_{axis}" for axis in AXES]
        ].to_numpy()
        normalized_points = (points - hip_center) / shoulder_width[:, None]
        for axis_index, axis in enumerate(AXES):
            normalized[f"pose_{landmark}_{axis}"] = normalized_points[:, axis_index]
    return normalized


def calculate_kinematics(
    values: np.ndarray, timestamps_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate velocity, acceleration, and jerk on an irregular time grid."""
    seconds = np.asarray(timestamps_ms, dtype=float) / 1000.0
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    values = np.asarray(values, dtype=float)
    velocity = np.gradient(values, seconds)
    acceleration = np.gradient(velocity, seconds)
    jerk = np.gradient(acceleration, seconds)
    return velocity, acceleration, jerk


def summarize(values: np.ndarray | pd.Series) -> dict[str, float]:
    """Return robust scalar summary statistics for one feature sequence."""
    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isnan(array)):
        raise ValueError("Cannot summarize an empty feature sequence.")
    return {
        "max": float(np.nanmax(array)),
        "min": float(np.nanmin(array)),
        "mean": float(np.nanmean(array)),
        "std": float(np.nanstd(array)),
        "median": float(np.nanmedian(array)),
    }


def _center_point(frame: pd.DataFrame) -> np.ndarray:
    columns = [
        [f"pose_{landmark}_{axis}" for axis in AXES]
        for landmark in (11, 12, 23, 24)
    ]
    points = np.stack([frame[group].to_numpy() for group in columns], axis=1)
    return points.mean(axis=1)


def extract_features_from_window(window: pd.DataFrame) -> dict[str, float]:
    """Extract flattened distance and kinematic summaries from one window."""
    normalized = normalize_pose(window)
    center = _center_point(normalized)

    def point(landmark: int) -> np.ndarray:
        return normalized[
            [f"pose_{landmark}_{axis}" for axis in AXES]
        ].to_numpy()

    head, left_hand, right_hand = point(0), point(16), point(15)
    left_shoulder, right_shoulder = point(11), point(12)
    distance_series = {
        "hands_distance": np.linalg.norm(right_hand - left_hand, axis=1),
        "head_left_hand_vertical": np.abs(head[:, 1] - left_hand[:, 1]),
        "head_right_hand_vertical": np.abs(head[:, 1] - right_hand[:, 1]),
        "left_hand_center_horizontal": np.abs(left_hand[:, 0] - center[:, 0]),
        "right_hand_center_horizontal": np.abs(right_hand[:, 0] - center[:, 0]),
        "head_center_distance": np.linalg.norm(head - center, axis=1),
        "shoulder_horizontal_distance": np.abs(
            left_shoulder[:, 0] - right_shoulder[:, 0]
        ),
    }

    features: dict[str, float] = {}
    for name, values in distance_series.items():
        for statistic, value in summarize(values).items():
            features[f"distance__{name}__{statistic}"] = value

    timestamps = normalized["timestamp"].to_numpy()
    for landmark in LANDMARKS:
        for axis in AXES:
            values = normalized[f"pose_{landmark}_{axis}"].to_numpy()
            velocity, acceleration, jerk = calculate_kinematics(values, timestamps)
            for signal_name, signal in {
                "position": values,
                "velocity": velocity,
                "acceleration": acceleration,
                "jerk": jerk,
            }.items():
                for statistic, value in summarize(signal).items():
                    features[
                        f"pose_{landmark}_{axis}__{signal_name}__{statistic}"
                    ] = value
    return features


def extract_window_features(
    frame: pd.DataFrame, window_size: int = 30, step_size: int = 30
) -> pd.DataFrame:
    """Extract one feature row per complete sliding window."""
    if window_size < 4:
        raise ValueError("window_size must be at least 4.")
    if step_size <= 0:
        raise ValueError("step_size must be positive.")
    prepared = prepare_pose_frame(frame)
    if len(prepared) < window_size:
        raise ValueError(
            f"window_size ({window_size}) exceeds the {len(prepared)} valid frames."
        )

    rows: list[dict[str, float | int]] = []
    for window_index, start in enumerate(
        range(0, len(prepared) - window_size + 1, step_size)
    ):
        window = prepared.iloc[start : start + window_size]
        row: dict[str, float | int] = {
            "window_index": window_index,
            "start_frame": start,
            "end_frame": start + window_size - 1,
        }
        row.update(extract_features_from_window(window))
        rows.append(row)
    return pd.DataFrame(rows)

