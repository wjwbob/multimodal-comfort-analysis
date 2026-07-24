"""Structured scoring of think-aloud transcripts with an OpenAI model."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

SYSTEM_PROMPT = """
You analyse think-aloud responses about clothing comfort. Score the response on
five dimensions from 0 to 100: valence, arousal, dominance, comfort, and
confidence. Base the scores only on the supplied question and transcript.
Return a JSON object with exactly those five lowercase keys and numeric values.
""".strip()


@dataclass(frozen=True)
class TranscriptScores:
    valence: float
    arousal: float
    dominance: float
    comfort: float
    confidence: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not 0 <= value <= 100:
                raise ValueError(f"{name} must be between 0 and 100.")


def parse_scores(payload: str) -> TranscriptScores:
    """Validate a model JSON response and convert it to typed scores."""
    cleaned = payload.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()
    values = json.loads(cleaned)
    expected = {"valence", "arousal", "dominance", "comfort", "confidence"}
    if set(values) != expected:
        raise ValueError(f"Expected score keys: {', '.join(sorted(expected))}")
    return TranscriptScores(**{key: float(values[key]) for key in expected})


async def score_transcript(
    question: str,
    transcript: str,
    *,
    model: str | None = None,
    client: object | None = None,
) -> TranscriptScores:
    """Score one transcript without logging or persisting its sensitive text."""
    if not question.strip() or not transcript.strip():
        raise ValueError("question and transcript must both be non-empty.")

    if client is None:
        try:
            from openai import AsyncOpenAI
        except ImportError as error:
            raise RuntimeError(
                "Install the optional OpenAI dependency: pip install -e '.[openai]'"
            ) from error
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY before scoring transcripts.")
        client = AsyncOpenAI(api_key=api_key)

    selected_model = model or os.environ.get("OPENAI_MODEL", "gpt-5.4")
    response = await client.chat.completions.create(
        model=selected_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nTranscript:\n{transcript}",
            },
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The model returned an empty response.")
    return parse_scores(content)

