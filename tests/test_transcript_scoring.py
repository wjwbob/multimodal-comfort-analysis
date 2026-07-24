import pytest

from multimodal_comfort.transcript_scoring import TranscriptScores, parse_scores


def test_parse_scores() -> None:
    scores = parse_scores(
        '{"valence": 60, "arousal": 30, "dominance": 70, '
        '"comfort": 80, "confidence": 90}'
    )
    assert scores == TranscriptScores(60, 30, 70, 80, 90)


def test_parse_scores_validates_range() -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        parse_scores(
            '{"valence": 101, "arousal": 30, "dominance": 70, '
            '"comfort": 80, "confidence": 90}'
        )

