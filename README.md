# Multimodal Comfort Analysis

A privacy-conscious research pipeline for studying perceived comfort from body
movement and think-aloud responses.

This repository is a cleaned, reusable presentation of a larger research
workspace. It focuses on the technical contribution while deliberately excluding
participant media, transcripts, identifiers, trained weights, and unpublished
results.

> 中文简介：本项目将 MediaPipe 姿态运动学、思维口述文本评分、分类评估与结果可视化整理为可复用的 Python 工具。公开版本仅包含代码和合成示例，不包含任何参与者数据。

## What this project demonstrates

- Windowed geometric and kinematic feature extraction from selected MediaPipe
  landmarks
- Hip-centred, shoulder-width pose normalization
- Velocity, acceleration, and jerk on irregular timestamp grids
- Structured scoring of think-aloud transcripts through an optional OpenAI client
- Participant-level accuracy and F1 evaluation
- Paired statistical comparison and confusion-matrix visualization
- A strict boundary between publishable code and sensitive research data

## Pipeline

```mermaid
flowchart LR
    A["Pose CSV<br/>private input"] --> B["Validate and normalize"]
    B --> C["Windowed distance and<br/>kinematic features"]
    C --> D["Comfort classifier"]
    E["Think-aloud transcript<br/>private input"] --> F["Structured transcript scoring"]
    F --> G["Comfort label"]
    D --> H["Participant-level evaluation"]
    G --> H
    H --> I["Metrics, statistical tests,<br/>and figures"]
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

Generate a deterministic synthetic pose sequence and extract three non-overlapping
windows:

```bash
python examples/generate_synthetic_pose.py
multimodal-comfort features \
  examples/synthetic_pose.csv \
  outputs/synthetic_features.csv \
  --window-size 30 \
  --step-size 30
```

Evaluate predictions stored in a CSV:

```bash
multimodal-comfort evaluate predictions.csv --output outputs/metrics.json
```

See [the data schema](docs/data-schema.md) for required columns.

## Optional transcript scoring

Install the optional client and provide credentials through the environment:

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-5.4"
```

On PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-5.4"
```

The scoring function validates a five-field JSON response (`valence`, `arousal`,
`dominance`, `comfort`, and `confidence`) and does not write transcript text to
disk. Applications remain responsible for approved data handling and retention.

## Repository structure

```text
.
├── src/multimodal_comfort/
│   ├── features.py            # pose normalization and feature extraction
│   ├── transcript_scoring.py  # optional structured language-model scoring
│   ├── evaluation.py          # metrics and paired statistics
│   ├── visualization.py       # confusion matrices
│   └── cli.py                 # command-line interface
├── examples/                  # synthetic-data generator
├── tests/                     # unit tests
├── docs/                      # data contract and privacy boundary
└── .github/workflows/ci.yml   # lint and test automation
```

## Design decisions

The public version uses `(position - hip centre) / shoulder width` for
dimensionally consistent pose normalization. It validates strictly increasing
timestamps, calculates derivatives on the actual time grid, keeps only complete
windows, and emits transparent feature names such as
`pose_15_x__velocity__std`.

Raw research material is excluded by `.gitignore`, but ignore rules are only a
last line of defence. Review every staged file before publishing. See
[SECURITY.md](SECURITY.md) for the project policy.

## Reproducibility

The synthetic generator provides a safe end-to-end smoke test. Real studies should
record software versions, window parameters, label thresholds, cross-validation
splits, random seeds, and the exact model identifier used for transcript scoring.

## Status

This is a research-code showcase and a foundation for reproducible experiments,
not a clinical or diagnostic system.

