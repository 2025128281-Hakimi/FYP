import json
import os

# GPT-6 Luna: OpenAI's most efficient model. Change it without editing code with
#   setx OPENAI_MODEL "gpt-4o-mini"
DEFAULT_MODEL = "gpt-6-luna"
# Reasoning models "think" before answering. Short feedback doesn't need much,
# and "low" keeps the page fast. Override with setx OPENAI_REASONING_EFFORT "medium".
DEFAULT_REASONING_EFFORT = "low"
MAX_ITEMS = 3

# These ranges are the SAME thresholds the Results page uses (frontend/script.js),
# so the AI never contradicts what the user sees there. They are separate from
# rubric.py, which was only used to label the training dataset.
RANGES = {
    "speech_rate": "110-160 words per minute is a good pace; below 110 is too slow; above 160 is too fast",
    "pitch_variation": "15-70 Hz is natural variation; below 15 Hz sounds monotone; above 70 Hz is too variable",
    "pauses": "0-4 noticeable pauses is acceptable; 5 or more is too frequent",
    "filler_words": "0-2 filler words is well controlled; 3 or more should be reduced",
}

SYSTEM_PROMPT = """You are a friendly public-speaking coach inside a presentation coaching app.
You receive measurements taken from one practice presentation and write short, personalised
feedback for the speaker.

Reference ranges used by the app (totals for the whole presentation):
{ranges}

Each measurement comes with an "assessment" that the app has already worked out from these
ranges. The assessment is always correct - follow it exactly:
- "good" measurements are strengths. Never list them as something to improve.
- For the others, the assessment says which direction to change (for example "too many"
  means the speaker should reduce it, "too slow" means speed up).

Rules:
- Base every point only on the measurements given. Do not invent problems or numbers.
- A measurement that is missing was not available; do not mention it.
- Mention the speaker's actual numbers where helpful.
- Give practical, specific actions the speaker can try next time.
- Write {max_items} or fewer strengths and {max_items} or fewer improvements.
- Each title is at most 6 words. Each text is 1-2 sentences, plain English, no markdown.

Reply with JSON only, in exactly this shape:
{{"overall": "2-3 sentence summary",
  "strengths": [{{"title": "...", "text": "..."}}],
  "improvements": [{{"title": "...", "text": "..."}}]}}"""


class RecommenderUnavailable(Exception):
    pass


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _assess(results: dict) -> dict:
    """Turns the raw results into measurements + an assessment that matches the
    Results page. Only these values are sent to OpenAI - never the audio."""
    measurements = {}

    wpm = _number(results.get("wpm"))
    if results.get("recognitionSupported") is not False and wpm:
        if wpm < 110:
            status = "too slow - should speak a little faster"
        elif wpm > 160:
            status = "too fast - should slow down"
        else:
            status = "good"
        measurements["speech rate (words per minute)"] = {"value": wpm, "assessment": status}

    pitch = _number(results.get("pitchStd"))
    if pitch is not None:
        if pitch < 15:
            status = "too flat (monotone) - should vary pitch more"
        elif pitch > 70:
            status = "too variable - should keep the voice steadier"
        else:
            status = "good"
        measurements["pitch variation (Hz)"] = {"value": pitch, "assessment": status}

    pauses = _number(results.get("pauseCount"))
    if pauses is not None:
        status = "good" if pauses <= 4 else "too many - should reduce hesitation pauses"
        measurements["noticeable pauses"] = {"value": pauses, "assessment": status}

    fillers = _number(results.get("fillerCount"))
    filler_measured = (results.get("recognitionSupported") is not False
                       or results.get("fillerDetectedBy") == "model")
    if fillers is not None and filler_measured:
        status = "good" if fillers <= 2 else "too many - should reduce 'um' and 'uh'"
        measurements["filler words (um/uh)"] = {"value": fillers, "assessment": status}

    duration = _number(results.get("durationSec"))
    if duration is not None:
        measurements["presentation length (seconds)"] = duration
    if results.get("qualityLabel") in ("good", "average", "poor"):
        measurements["overall rating"] = results["qualityLabel"]
    if results.get("modelLabel") in ("good", "average", "poor"):
        measurements["rating from the Conformer model (voice only)"] = results["modelLabel"]
    score = _number(results.get("overallScore"))
    if score is not None:
        measurements["overall score out of 100"] = score

    return measurements


def _clean_items(items) -> list:
    cleaned = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("title") and item.get("text"):
            cleaned.append({"title": str(item["title"])[:80], "text": str(item["text"])[:400]})
    return cleaned[:MAX_ITEMS]


def generate_recommendations(results: dict) -> dict:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RecommenderUnavailable("OPENAI_API_KEY is not set")
    try:
        from openai import OpenAI
    except ImportError:
        raise RecommenderUnavailable("the openai package is not installed")

    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    ranges = "\n".join(f"- {name.replace('_', ' ')}: {text}" for name, text in RANGES.items())

    extra = {}
    # Older models such as gpt-4o-mini don't accept a reasoning effort, so only
    # send it to the newer reasoning models.
    if not model.startswith(("gpt-4", "gpt-3")):
        extra["reasoning_effort"] = os.environ.get("OPENAI_REASONING_EFFORT",
                                                   DEFAULT_REASONING_EFFORT)

    client = OpenAI(timeout=30, max_retries=1)
    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system",
             "content": SYSTEM_PROMPT.format(ranges=ranges, max_items=MAX_ITEMS)},
            {"role": "user", "content": "Measurements:\n" + json.dumps(_assess(results), indent=2)},
        ],
        extra_body=extra or None,
    )

    data = json.loads(response.choices[0].message.content)
    result = {
        "overall": str(data.get("overall", ""))[:600],
        "strengths": _clean_items(data.get("strengths")),
        "improvements": _clean_items(data.get("improvements")),
    }
    if not result["strengths"] and not result["improvements"]:
        raise ValueError("the AI reply had no recommendations")
    return result
