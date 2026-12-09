INF = float("inf")

# Version 1: the rubric that labelled the original dataset (used by the deployed model).
# Kept unchanged so the first results can still be reproduced.
RUBRIC_RANGES = {
    "speech_rate_wpm": {
        "good": [(120, 160)],
        "average": [(110, 120)],
    },
    "filler_per_min": {
        "good": [(0, 5)],
        "average": [(5, 12)],
    },
    "pause_per_min": {
        "good": [(4, 8)],
        "average": [(3, 4), (8, 15)],
    },
    "pitch_std_hz": {
        "good": [(20, 40)],
        "average": [(10, 20), (40, INF)],
    },
}


# Version 2: ranges fitted to how experienced TED speakers actually talk.
# Under v1, 81% of TED clips failed speech rate (TED median is 186 WPM).
RUBRIC_RANGES_V2 = {
    "speech_rate_wpm": {
        "good": [(150, 195)],
        "average": [(130, 150), (195, 215)],
    },
    "filler_per_min": {
        "good": [(0, 4)],
        "average": [(4, 8)],
    },
    "pause_per_min": {
        "good": [(6, 13)],
        "average": [(3, 6), (13, 18)],
    },
    "pitch_std_hz": {
        "good": [(22, 55)],
        "average": [(12, 22), (55, 75)],
    },
}

RUBRICS = {"v1": RUBRIC_RANGES, "v2": RUBRIC_RANGES_V2}


def _in_any(value: float, ranges: list) -> bool:
    return any(lo <= value <= hi for lo, hi in ranges)


def _classify_value(value: float, ranges: dict) -> str:
    if _in_any(value, ranges["good"]):
        return "good"
    if _in_any(value, ranges["average"]):
        return "average"
    return "poor"


def score_metrics(features: dict, version: str = "v1") -> dict:
    scores = {}
    for metric_name, ranges in RUBRICS[version].items():
        if metric_name in features and features[metric_name] is not None:
            scores[metric_name] = _classify_value(features[metric_name], ranges)
    return scores


def combine_label(scores: dict) -> str:
    if not scores:
        return "average"

    good_count = sum(1 for v in scores.values() if v == "good")
    poor_count = sum(1 for v in scores.values() if v == "poor")

    if good_count >= 3:
        return "good"
    if poor_count >= 2:
        return "poor"
    return "average"


def combine_label_v2(scores: dict) -> str:
    """Stricter rule: "good" needs 3+ good metrics and none poor."""
    if not scores:
        return "average"

    good_count = sum(1 for v in scores.values() if v == "good")
    poor_count = sum(1 for v in scores.values() if v == "poor")

    if good_count >= 3 and poor_count == 0:
        return "good"
    if poor_count >= 2 or (poor_count == 1 and good_count <= 1):
        return "poor"
    return "average"


def label_from_features(features: dict, version: str = "v1") -> tuple[str, dict]:
    scores = score_metrics(features, version)
    combine = combine_label_v2 if version == "v2" else combine_label
    return combine(scores), scores


if __name__ == "__main__":
    examples = [
        {"speech_rate_wpm": 135, "filler_per_min": 2, "pause_per_min": 6, "pitch_std_hz": 30},
        {"speech_rate_wpm": 115, "filler_per_min": 8, "pause_per_min": 12, "pitch_std_hz": 17},
        {"speech_rate_wpm": 100, "filler_per_min": 14, "pause_per_min": 2, "pitch_std_hz": 8},
    ]
    for version in RUBRICS:
        print(f"Rubric {version}:")
        for ex in examples:
            label, scores = label_from_features(ex, version)
            print(f"  {ex} -> {label}  (per-metric: {scores})")
