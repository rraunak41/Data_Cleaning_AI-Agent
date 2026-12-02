"""
ai_agent.py
------------------
Thin wrapper around Groq and OpenAI-compatible APIs that turns dataset metadata into
plain-English insights. If no valid API key is configured, every
function falls back to a simple rule-based summary instead of crashing
the app — this is the "graceful degradation" the assignment asks for.
"""

import os
from typing import Any, Dict

import pandas as pd
from dotenv import load_dotenv

from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def provider_config():
    for provider, variable, model, url in (
        ("Groq", "GROQ_API_KEY", "openai/gpt-oss-20b", "https://api.groq.com/openai/v1"),
        ("OpenAI", "OPENAI_API_KEY", "gpt-4o-mini", "https://api.openai.com/v1"),
    ):
        key = os.getenv(variable, "").strip()
        if key and key.lower() not in ("your_openai_api_key_here", "your_groq_api_key_here"):
            return provider, key, os.getenv(provider.upper() + "_MODEL") or model, url
    return None, None, None, None


MODEL_NAME = provider_config()[2]


def _get_client():
    provider, key, _, url = provider_config()
    if not key:
        return None
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=url, timeout=30.0, max_retries=0)


def _complete(prompt, temperature, max_tokens):
    client = _get_client()
    if client is None:
        raise ValueError("No API key configured")
    response = client.chat.completions.create(
        model=provider_config()[2],
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise ValueError("Empty model response")
    return answer.strip()


def _safe_error(exc):
    # Do not expose credentials or raw HTTP response bodies in the UI.
    status = getattr(exc, "status_code", None)
    return type(exc).__name__ + (f" (HTTP {status})" if status else "")


def _fallback_audit(metadata: Dict[str, Any]) -> str:
    """Rule-based summary used when the OpenAI API is unavailable."""
    lines = ["[Fallback mode — LLM unavailable; deterministic report]", ""]
    lines.append(f"- Rows: {metadata.get('initial_rows')} -> {metadata.get('final_rows')}")
    lines.append(f"- Duplicates removed: {metadata.get('duplicates_dropped')}")
    lines.append(
        f"- Missing values: {metadata.get('nulls_before')} -> {metadata.get('nulls_after')} "
        "(filled using median/mode imputation)"
    )
    lines.append(f"- Columns: {', '.join(metadata.get('columns', []))}")
    return "\n".join(lines)


def generate_data_audit_summary(metadata: Dict[str, Any], sample_df: pd.DataFrame) -> str:
    """Produce an executive-style summary of the cleaning pass. Uses the
    LLM when available, otherwise a deterministic fallback."""
    sample_preview = sample_df.head(5).to_dict(orient="records")

    prompt = f"""
You are a data quality analyst. Write a short, executive-ready summary
(4-6 sentences, plain English, no bullet lists) of a data cleaning run.

Metadata: {metadata}
Sample rows (first 5): {sample_preview}

Mention: how many rows/duplicates were affected, how missing values
were handled, and one practical observation about the data quality.
"""

    try:
        return _complete(prompt, 0.4, 1200)
    except Exception as exc:
        return _fallback_audit(metadata) + f"\n\n[AI call failed, showing fallback. Error: {_safe_error(exc)}]"


def _fallback_recommendations(df_profile: Dict[str, Any]) -> str:
    lines = ["[Fallback mode — LLM unavailable; deterministic report]", ""]
    for col, info in df_profile.items():
        lines.append(f"- {col}: dtype={info.get('dtype')}, missing={info.get('missing_pct')}%")
    lines.append("\nGeneral suggestion: scale numeric features, one-hot encode low-cardinality "
                 "text columns, and review high-missingness columns manually.")
    return "\n".join(lines)


def recommend_cleaning_strategies(df_profile: Dict[str, Any]) -> str:
    """Given a per-column profile (dtype, missing %, cardinality, etc.),
    ask the LLM for tailored preprocessing recommendations."""
    prompt = f"""
You are a senior data engineer. Given this column-level profile of a
dataset, suggest concrete preprocessing steps per column (imputation
strategy, encoding, scaling, or flags for manual review). Keep it to a
short bullet list, one line per column.

Column profile: {df_profile}
"""

    try:
        return _complete(prompt, 0.3, 1600)
    except Exception as exc:
        return _fallback_recommendations(df_profile) + f"\n\n[AI call failed, showing fallback. Error: {_safe_error(exc)}]"


def build_df_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Helper: build the per-column profile dict expected by
    recommend_cleaning_strategies()."""
    profile = {}
    for col in df.columns:
        profile[col] = {
            "dtype": str(df[col].dtype),
            "missing_pct": round(float(df[col].isna().mean()) * 100, 2),
            "unique_values": int(df[col].nunique(dropna=True)),
        }
    return profile
