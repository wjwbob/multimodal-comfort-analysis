"""Generate a deterministic, non-human pose CSV for a safe end-to-end demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LANDMARKS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
BASE_POINTS = {
    0: (0.0, 1.8, 0.0),
    11: (-0.3, 1.4, 0.0),
    12: (0.3, 1.4, 0.0),
    13: (-0.55, 1.1, 0.0),
    14: (0.55, 1.1, 0.0),
    15: (-0.7, 0.8, 0.0),
    16: (0.7, 0.8, 0.0),
    23: (-0.2, 0.7, 0.0),
    24: (0.2, 0.7, 0.0),
}


def generate_pose(frames: int = 90, frame_rate: float = 30.0) -> pd.DataFrame:
    if frames < 4 or frame_rate <= 0:
        raise ValueError("frames must be at least 4 and frame_rate must be positive.")
    time = np.arange(frames) / frame_rate
    data: dict[str, np.ndarray] = {"timestamp_ms": time * 1000}
    for landmark in LANDMARKS:
        base_x, base_y, base_z = BASE_POINTS[landmark]
        phase = landmark / 10
        data[f"pose_{landmark}_x"] = base_x + 0.03 * np.sin(2 * np.pi * time + phase)
        data[f"pose_{landmark}_y"] = base_y + 0.02 * np.cos(2 * np.pi * time + phase)
        data[f"pose_{landmark}_z"] = base_z + 0.01 * np.sin(np.pi * time + phase)
    return pd.DataFrame(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("examples/synthetic_pose.csv"))
    parser.add_argument("--frames", type=int, default=90)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    generate_pose(arguments.frames).to_csv(arguments.output, index=False)
    print(f"Wrote synthetic pose data to {arguments.output}")


if __name__ == "__main__":
    main()

