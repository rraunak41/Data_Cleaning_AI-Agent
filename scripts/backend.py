"""
backend.py
------------------
FastAPI REST API exposing the data pipeline as endpoints:
  GET  /health     - simple liveness check
  POST /ingest      - upload a CSV file, get back JSON records
  POST /clean        - clean a JSON payload of records
  POST /preprocess    - run outlier capping + encoding + scaling
  POST /ai-audit    - generate an AI (or fallback) summary of a cleaning run

Run with:
  uvicorn scripts.backend:app --reload --port 8000
"""

from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from scripts.data_cleaning import clean_data
from scripts.pipeline import read_csv, preprocess_frame, records
from scripts.ai_agent import build_df_profile, generate_data_audit_summary, recommend_cleaning_strategies

app = FastAPI(title="AI Data Cleaning & Preprocessing Agent")

# ---------- Pydantic schemas ----------

class RecordsPayload(BaseModel):
    records: List[Dict[str, Any]]


class PreprocessPayload(BaseModel):
    records: List[Dict[str, Any]]
    exclude_cols: Optional[List[str]] = None


class AuditPayload(BaseModel):
    records: List[Dict[str, Any]]
    metadata: Dict[str, Any]


# ---------- Endpoints ----------

@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    try:
        df = read_csv(file.file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")

    return {"row_count": len(df), "records": records(df)}


@app.post("/clean")
def clean(payload: RecordsPayload) -> Dict[str, Any]:
    df = pd.DataFrame(payload.records)
    if df.empty:
        raise HTTPException(status_code=400, detail="No records provided.")

    try:
        cleaned_df, metadata = clean_data(df)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {"records": records(cleaned_df), "metadata": metadata}


@app.post("/preprocess")
def preprocess(payload: PreprocessPayload) -> Dict[str, Any]:
    df = pd.DataFrame(payload.records)
    if df.empty:
        raise HTTPException(status_code=400, detail="No records provided.")

    try:
        df, capped_counts = preprocess_frame(df, payload.exclude_cols)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc

    return {"records": records(df), "outliers_capped": capped_counts}


@app.post("/ai-audit")
def ai_audit(payload: AuditPayload) -> Dict[str, Any]:
    df = pd.DataFrame(payload.records)
    if df.empty:
        raise HTTPException(status_code=400, detail="No records provided.")

    summary = generate_data_audit_summary(payload.metadata, df)
    profile = build_df_profile(df)
    recommendations = recommend_cleaning_strategies(profile)

    return {"summary": summary, "recommendations": recommendations}
