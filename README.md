# AI Data Cleaning & Preprocessing Agent

Inspect messy CSV files, clean whole records, prepare features and download a JSON
audit trail. Streamlit and FastAPI share the same transformations. The optional
Groq or OpenAI integration explains results without receiving sample rows from
the dashboard. The local report runs without credentials.

## Architecture (high level)

```
                 ┌────────────────────┐
   CSV / API /   │   Ingestion Layer   │
   PostgreSQL ─▶ │  (scripts/data_    │
                 │   ingestion.py)     │
                 └──────────┬─────────┘
                            ▼
                 ┌────────────────────┐
                 │   Cleaning Layer    │
                 │ (scripts/data_      │
                 │  cleaning.py)       │
                 │ - snake_case cols   │
                 │ - dedupe whole rows │
                 │ - null normalize    │
                 │ - median/mode fill  │
                 └──────────┬─────────┘
                            ▼
                 ┌────────────────────┐
                 │ Preprocessing Layer │
                 │ (scripts/           │
                 │  preprocessing.py)  │
                 │ - IQR outlier cap   │
                 │ - one-hot encode    │
                 │ - z-score scaling   │
                 └──────────┬─────────┘
                            ▼
                 ┌────────────────────┐
                 │   AI Layer (LLM)    │
                 │ (scripts/           │
                 │  ai_agent.py)       │
                 │ - audit summary     │
                 │ - recommendations   │
                 │ - graceful fallback │
                 └──────────┬─────────┘
                            ▼
        ┌───────────────────┴────────────────────┐
        ▼                                         ▼
┌───────────────┐                        ┌────────────────────┐
│ FastAPI Backend│                        │ Streamlit Dashboard │
│ (scripts/      │◀──── optional  ─────▶ │ (app/app.py)        │
│  backend.py)   │      REST calls        │ runs pipeline       │
└───────────────┘                        │ directly for demos   │
                                          └────────────────────┘
```

The Streamlit app calls the pipeline functions directly (simplest to run
and demo). The FastAPI backend exposes the same logic as REST endpoints,
so you can show both a "notebook-style" UI and a "real service" API in
the same project.

## Project structure

```
AI_Data_Cleaning/
├── .env.example
├── requirements.txt
├── README.md
├── test_pipeline.py
├── scripts/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── data_cleaning.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── ai_agent.py
│   └── backend.py
└── app/
    └── app.py
```

## Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

- Leave both GROQ_API_KEY and OPENAI_API_KEY blank for a local audit. Groq takes precedence when both are configured.
- `DB_*` variables are only needed if you want to test `ingest_db()`
  against a real PostgreSQL database.

### 4. (Optional) Set up a local PostgreSQL test database

```bash
# using psql
createdb ai_data_cleaning
psql ai_data_cleaning -c "CREATE TABLE sample (id SERIAL PRIMARY KEY, name TEXT, age INT);"
psql ai_data_cleaning -c "INSERT INTO sample (name, age) VALUES ('Alice', 30), ('Bob', NULL);"
```

## Running the project

### Streamlit dashboard (main demo, no backend needed)

```bash
streamlit run app/app.py
```

### FastAPI backend (optional, for the REST API)

**PowerShell (run in a separate terminal):**
```powershell
uvicorn scripts.backend:app --reload --port 8000
```

Then open `http://localhost:8000/docs` for interactive Swagger docs.

### Running both concurrently (PowerShell)

```powershell
Start-Process powershell -ArgumentList "uvicorn scripts.backend:app --reload --port 8000"
streamlit run app/app.py
```

## Two-minute walkthrough

1. Open **Sample orders** and compare orders 001 and 002. Their business values
   match, but they represent distinct orders. A second copy of 002 is a duplicate.
2. Select **Clean data**. Nine rows become eight. The audit explains how the missing
   region and order value were filled. Compare missing values at import with the
   normalized count, which includes the space-padded null marker.
3. Select **Prepare features**. Leave returned protected. Inspect the one capped
   order value, then remove the exclusion and watch the stale feature export disappear.
4. Generate a local audit with both API keys unset. Download the cleaned CSV,
   feature CSV and transformation log. Select Upload CSV to clear sample results.

## Scope and checks

Run `python -m unittest -v` from the repository root. Tests exercise the CSV API,
record identity, column collisions, missing values, feature expansion and dashboard state.

Review null markers and the ID naming convention (id or names ending in _id) for each
dataset. Missing IDs and fully empty columns are left for review. Exclusions apply
during preprocessing only. This app fits transformations on the supplied batch.
For model evaluation, split first and fit imputation, encoding and scaling on training
data only. Treat column names and metadata as potentially sensitive when enabling AI.
