# Data schema

## Pose input

Each row represents one video frame. The extractor accepts `timestamp` or
`timestamp_ms`, interpreted as milliseconds. It requires MediaPipe pose landmarks
0, 11, 12, 13, 14, 15, 16, 23, and 24 on the `x`, `y`, and `z` axes.

Column names can use either form:

- `pose_11_x`
- `landmark_11_x`

Frames with missing required values are removed before windowing. At least four
complete frames are needed because jerk is the third time derivative.

## Evaluation input

The evaluation command expects one row per prediction and uses these columns by
default:

| Column | Meaning |
| --- | --- |
| `True_Label` | Ground-truth class |
| `Predicted_Label` | Predicted class |
| `Participant_ID` | Optional grouping identifier for participant-level metrics |

The default comfort classes are low (`1`), medium (`2`), and high (`3`).

## Privacy boundary

Raw videos, audio, transcripts, participant identifiers, trained weights, and
checkpoints are outside the public repository boundary. Use synthetic data for
demonstrations and keep research data in approved institutional storage.

