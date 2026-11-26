"""Automated quality scorer (deterministic rubric + optional LLM-as-a-judge)."""

from __future__ import annotations

import json
import re
from typing import Any

import litellm


def evaluate_response(
    *,
    prompt: str,
    response_text: str,
    rubric: dict[str, Any],
) -> float:
    """Score a model response from 0.0 to 100.0 using the item's deterministic rubric."""
    if not response_text or not response_text.strip():
        return 0.0

    r_type = rubric.get("type", "contains_all")
    text_lower = response_text.lower()

    if r_type == "sentiment":
        expected = str(rubric["expected"]).lower()
        found = re.findall(r"\b(positive|negative|neutral)\b", text_lower)
        if not found:
            return 0.0
        return 100.0 if found[0] == expected else 0.0

    if r_type == "json_fields":
        parsed = _extract_json(response_text)
        if not isinstance(parsed, dict):
            return 0.0
        required_keys = [str(k).lower() for k in rubric.get("required_keys", [])]
        if not required_keys:
            return 100.0
        lower_keys = {str(k).lower(): v for k, v in parsed.items()}
        matched = sum(1 for k in required_keys if k in lower_keys and lower_keys[k] not in (None, ""))
        base_score = 40.0  # valid JSON object
        return round(base_score + 60.0 * (matched / len(required_keys)), 2)

    if r_type == "entities":
        expected_entities = [str(e).lower() for e in rubric.get("expected_entities", [])]
        if not expected_entities:
            return 100.0
        hits = sum(1 for ent in expected_entities if ent in text_lower)
        parsed = _extract_json(response_text)
        json_bonus = 20.0 if isinstance(parsed, dict) else 0.0
        return round(json_bonus + 80.0 * (hits / len(expected_entities)), 2)

    if r_type == "contains_all":
        keywords = [str(k).lower() for k in rubric.get("keywords", [])]
        if not keywords:
            return 100.0
        hits = sum(1 for kw in keywords if kw in text_lower)
        min_len = int(rubric.get("min_length", 5))
        len_bonus = 10.0 if len(response_text.strip()) >= min_len else 0.0
        return round(len_bonus + 90.0 * (hits / len(keywords)), 2)

    if r_type == "contains_any":
        keywords = [str(k).lower() for k in rubric.get("keywords", [])]
        if not keywords:
            return 100.0
        return 100.0 if any(kw in text_lower for kw in keywords) else 20.0

    return 100.0


async def evaluate_with_llm_judge(
    *,
    prompt: str,
    response_text: str,
    criteria: str,
    judge_model: str = "gpt-4o-mini",
) -> float:
    """Optional LLM-as-a-judge scorer returning a 0-100 score via LiteLLM."""
    judge_prompt = (
        "Score the assistant response from 0 to 100 based strictly on accuracy and completeness.\n"
        f"Criteria: {criteria}\n"
        f"User Prompt: {prompt}\n"
        f"Assistant Response: {response_text}\n"
        'Respond ONLY with JSON: {"score": <int 0-100>}'
    )
    resp = await litellm.acompletion(
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content or "{}"
    parsed = _extract_json(raw)
    if isinstance(parsed, dict) and "score" in parsed:
        return float(max(0.0, min(100.0, float(parsed["score"]))))
    return 0.0


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
    return None
