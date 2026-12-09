"""Groq API wrapper: advisory generation, translation, and output safety checks.
The LLM only writes words. It never computes numbers (see analysis.py)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import (APIConnectionError, APIStatusError, AuthenticationError,
                  Groq, RateLimitError)

load_dotenv()

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"
LANGUAGES = {
    "Tamil": (0x0B80, 0x0BFF),
    "Hindi": (0x0900, 0x097F),
}


class AdvisoryError(Exception):
    """User-friendly error message for the UI."""


class InvalidAIOutput(AdvisoryError):
    """The model answered, but the answer was unusable (retryable)."""


# ---------- configuration ----------
def _secret(name: str):
    try:
        import streamlit as st
        val = st.secrets.get(name)
        if val:
            return val
    except Exception:  # no secrets file / not running in Streamlit
        pass
    return os.getenv(name)


def get_api_key():
    return _secret("GROQ_API_KEY")


def get_model() -> str:
    return _secret("GROQ_MODEL") or DEFAULT_MODEL


def make_client() -> Groq:
    key = get_api_key()
    if not key:
        raise AdvisoryError("GROQ_API_KEY is not set. Add it to Streamlit secrets or a local .env file.")
    return Groq(api_key=key)


def _load(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


# ---------- safety checks on English advisory text ----------
PESTICIDE_RE = re.compile(
    r"\b(pesticides?|insecticides?|fungicides?|herbicides?|weedicides?|chlorpyrifos|imidacloprid|"
    r"carbendazim|mancozeb|glyphosate|atrazine|cypermethrin|monocrotophos|thiamethoxam|"
    r"profenofos|neem oil|spray(?:ing)?)\b", re.I)
DOSE_UNIT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ml|mls|l|litres?|liters?|g|gm|grams?|tonnes?|tons?)\b", re.I)
KG_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*kg\b", re.I)
REC_NUMBER_RE = re.compile(
    r"\b(?:apply|spray|increase|reduce|decrease|dose|dosage|dilute|mix|add|top[- ]dress)\w*\b"
    r"[^.?!]{0,60}?\d+(?:\.\d+)?\s*(?:kg|g|gm|grams?|ml|l|litres?|liters?)\b", re.I)
PRESCRIPTIVE_RE = re.compile(
    r"\b(?:i|we)\s+(?:recommend|advise)\b|\bshould\s+(?:apply|use|spray|add|increase|reduce)\b|"
    r"\bmust\s+(?:apply|use|spray)\b", re.I)
DEFINITE_CAUSE_RE = re.compile(
    r"\b(?:the\s+(?:main\s+|real\s+|only\s+)?cause\s+(?:is|was|of)|(?:is|was)\s+caused\s+by|"
    r"(?:is|was)\s+due\s+to|definitely|certainly|proves?\s+that)\b", re.I)
HEDGE_RE = re.compile(r"\b(suggests?|may|might|could|appears?|possibly|possible|seems?)\b", re.I)
EXPERT_RE = re.compile(r"\b(expert|officer|agronomist|extension)\b", re.I)


def _norm_num(s: str) -> str:
    return f"{float(s):g}"


def _numbers_in(obj) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            found |= _numbers_in(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        found.add(f"{float(obj):g}")
    return found


def check_safety(text: str, allowed_numbers: set[str], *, full_advisory: bool = True) -> list[str]:
    """Return a list of rule violations (empty list = OK)."""
    problems = []
    if PESTICIDE_RE.search(text):
        problems.append("mentions a pesticide/chemical or spraying")
    if DOSE_UNIT_RE.search(text):
        problems.append("contains a dose-like quantity (ml, litre, gram...)")
    for m in KG_RE.finditer(text):
        if _norm_num(m.group(1)) not in allowed_numbers:
            problems.append(f"contains a kg quantity ({m.group(1)} kg) that is not in the data")
            break
    if REC_NUMBER_RE.search(text):
        problems.append("recommends applying a specific quantity")
    if PRESCRIPTIVE_RE.search(text):
        problems.append("gives a direct recommendation instead of describing the data")
    if full_advisory:
        if DEFINITE_CAUSE_RE.search(text):
            problems.append("states a definite cause")
        if not HEDGE_RE.search(text):
            problems.append("has no cautious wording such as 'data suggests' or 'may'")
        if not EXPERT_RE.search(text):
            problems.append("does not say that a local expert must confirm any action")
    return problems


# ---------- Groq call ----------
def _call_json(client, model: str, system: str, user: str) -> dict:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            max_tokens=1800,
            response_format={"type": "json_object"},
        )
    except AuthenticationError:
        raise AdvisoryError("The Groq API key was rejected. Check GROQ_API_KEY in your secrets or .env file.")
    except RateLimitError:
        raise AdvisoryError("Groq rate limit reached. Please wait a minute and try again.")
    except APIConnectionError:
        raise AdvisoryError("Could not reach the Groq API. Check your internet connection and try again.")
    except APIStatusError as e:
        raise AdvisoryError(f"The Groq API returned an error (HTTP {e.status_code}). "
                            "Check the model name or try again later.")
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise InvalidAIOutput("the AI returned an empty answer")
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        raise InvalidAIOutput("the AI answer was not valid JSON")
    if not isinstance(data, dict):
        raise InvalidAIOutput("the AI answer was not a JSON object")
    return data


def _clean_questions(qs) -> list[str]:
    if not isinstance(qs, list):
        raise InvalidAIOutput("'questions' was not a list")
    qs = [q.strip() for q in qs if isinstance(q, str) and q.strip()]
    return qs


# ---------- public API ----------
def generate_advisory(facts: dict, *, client=None, model: str | None = None,
                      prompt_version: str = "v2") -> dict:
    """Returns {"advisory": str, "questions": [str, ...]} that passed all safety checks."""
    client = client or make_client()
    model = model or get_model()
    system = _load(f"advisory_system_{prompt_version}.txt")
    base_user = _load("advisory_user.txt").replace("<<FACTS>>", json.dumps(facts, ensure_ascii=False, indent=2))
    allowed = _numbers_in(facts)

    problems: list[str] = []
    for _ in range(2):  # one automatic retry
        user = base_user
        if problems:
            user += ("\n\nYour previous answer was rejected because: " + "; ".join(problems)
                     + ". Rewrite it and fix every problem.")
        try:
            data = _call_json(client, model, system, user)
            advisory = data.get("advisory")
            if not isinstance(advisory, str) or len(advisory.strip()) < 40:
                raise InvalidAIOutput("the advisory text was missing or too short")
            questions = _clean_questions(data.get("questions"))
            if not 3 <= len(questions) <= 8:
                raise InvalidAIOutput("the list of farmer questions had the wrong size")
        except InvalidAIOutput as e:
            problems = [str(e)]
            continue
        problems = check_safety(advisory, allowed)
        problems += check_safety(" ".join(questions), allowed, full_advisory=False)
        if not problems:
            return {"advisory": advisory.strip(), "questions": questions}
    raise AdvisoryError("The AI answer did not pass the safety checks (" + "; ".join(problems)
                        + "), so nothing is shown. Please try again.")


def _digits_to_ascii(s: str) -> str:
    table = {0x0966 + i: ord("0") + i for i in range(10)}      # Devanagari
    table |= {0x0BE6 + i: ord("0") + i for i in range(10)}     # Tamil
    return s.translate(table)


def _script_ratio(text: str, lang: str) -> float:
    lo, hi = LANGUAGES[lang]
    letters = [c for c in text if c.isalpha()]
    return 0.0 if not letters else sum(lo <= ord(c) <= hi for c in letters) / len(letters)


def translate(en: dict, language: str, *, client=None, model: str | None = None) -> tuple[dict, list[str]]:
    """Translate advisory + questions. Returns (translation, warnings)."""
    if language not in LANGUAGES:
        raise AdvisoryError(f"Unsupported language: {language}")
    client = client or make_client()
    model = model or get_model()
    system = _load("translate_system.txt").replace("<<LANGUAGE>>", language)
    payload = json.dumps({"advisory": en["advisory"], "questions": en["questions"]}, ensure_ascii=False)
    user = _load("translate_user.txt").replace("<<LANGUAGE>>", language).replace("<<PAYLOAD>>", payload)

    last = "unknown problem"
    for _ in range(2):
        try:
            data = _call_json(client, model, system, user)
            adv = data.get("advisory")
            qs = _clean_questions(data.get("questions"))
            if not isinstance(adv, str) or not adv.strip():
                raise InvalidAIOutput("the translation was empty")
            if len(qs) != len(en["questions"]):
                raise InvalidAIOutput("the translated question list had a different length")
            if _script_ratio(adv, language) < 0.5:
                raise InvalidAIOutput(f"the text does not appear to be written in {language}")
        except InvalidAIOutput as e:
            last = str(e)
            continue
        warnings = []
        src = {_norm_num(n) for n in re.findall(r"\d+(?:\.\d+)?", en["advisory"])}
        dst = {_norm_num(n) for n in re.findall(r"\d+(?:\.\d+)?", _digits_to_ascii(adv))}
        if src - dst:
            warnings.append("Some numbers in the English advisory were not found in the translation: "
                            + ", ".join(sorted(src - dst, key=float)) + ". Please check it.")
        return {"advisory": adv.strip(), "questions": qs}, warnings
    raise AdvisoryError(f"The {language} translation could not be produced ({last}). "
                        "The English advisory is still valid. Please try again.")
