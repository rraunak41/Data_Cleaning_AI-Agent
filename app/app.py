"""Run from the repository root with streamlit run app/app.py."""
import json
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ai_agent import (build_df_profile, generate_data_audit_summary,
                              provider_config, recommend_cleaning_strategies)
from scripts.data_cleaning import clean_data
from scripts.pipeline import preprocess_frame, read_csv

DEMO = b"""Order ID,Region,OrderValue,Returned
001, North ,120,0
002,North,120,0
002,North,120,0
003,South,,1
004, null ,100,0
005,East,110,0
006,South,130,0
007,East,105,0
008,North,4500,0
"""
st.set_page_config(page_title="Data quality studio", layout="wide")
st.title("Data quality studio")
st.caption("Inspect a CSV, review every transformation and export the result.")
source = st.sidebar.radio("Dataset", ["Sample orders", "Upload CSV"])
if source == "Upload CSV":
    upload = st.sidebar.file_uploader("Choose a UTF-8 CSV", type="csv")
    content = upload.getvalue() if upload else None
else:
    content = DEMO
    st.sidebar.info("Look for a duplicate, two missing values and one unusually large order.")

state = st.session_state
if state.get("content") != content:
    for key in ("raw", "clean", "features", "report", "protected"):
        state.pop(key, None)
    state.content = content
if content is None:
    st.info("Choose a file in the sidebar to start.")
    st.stop()
if "raw" not in state:
    try:
        state.raw = read_csv(BytesIO(content))
    except ValueError:
        st.error("Check the CSV encoding, delimiters and data rows. Use UTF-8 and a header.")
        st.stop()

raw = state.raw
a, b, c, d = st.columns(4)
a.metric("Input rows", len(raw))
b.metric("Columns", len(raw.columns))
c.metric("Exact duplicates", int(raw.duplicated().sum()))
d.metric("Missing at import", int(raw.isna().sum().sum()))
inspect, prepare, audit, export = st.tabs(["Inspect & clean", "Preprocess", "Audit", "Export"])
with inspect:
    st.subheader("Source preview")
    st.dataframe(raw.head(50), use_container_width=True)
    st.caption("Normalize names and blanks, remove duplicate rows including IDs, then fill gaps with median or mode.")
    if st.button("Clean data", type="primary"):
        try:
            state.clean = clean_data(raw)
            state.pop("features", None)
            state.pop("report", None)
        except ValueError as exc:
            st.error(str(exc))
    if "clean" in state:
        cleaned, meta = state.clean
        st.success(f"{len(cleaned)} rows retained · {meta['duplicates_dropped']} duplicates removed · "
                   f"Missing values after normalization: {meta['nulls_before']} → {meta['nulls_after']}")
        st.dataframe(pd.DataFrame(meta["audit"]), use_container_width=True)
        with st.expander("Preview cleaned rows"):
            st.dataframe(cleaned.head(50), use_container_width=True)

if "clean" not in state:
    for tab in (prepare, audit, export):
        tab.info("Select Clean data in the first tab to continue.")
    st.stop()

with prepare:
    st.subheader("Feature preparation")
    st.caption("IQR capping → one-hot encoding → standardization. IDs are skipped automatically.")
    protected = st.multiselect("Keep unchanged during preprocessing", list(cleaned.columns),
                               default=["returned"] if source == "Sample orders" else [],
                               key="protected")
    if "features" in state and protected != state.features[2]:
        state.pop("features")
    if st.button("Prepare features"):
        try:
            frame, counts = preprocess_frame(cleaned, protected)
            state.features = (frame, counts, protected)
        except ValueError as exc:
            st.error(str(exc))
    if "features" in state:
        frame, counts, _ = state.features
        st.write(f"{len(frame.columns)} output columns · {sum(counts.values())} values capped")
        if counts:
            st.json(counts)
        st.dataframe(frame.head(50), use_container_width=True)

with audit:
    provider = provider_config()[0]
    st.caption(f"Send column names, statistics and cleaning metadata to {provider} for analysis."
               if provider else "Local rule-based report · No API key required")
    if st.button("Generate audit"):
        with st.spinner("Reviewing data quality…"):
            state.report = [generate_data_audit_summary(meta, cleaned),
                            recommend_cleaning_strategies(build_df_profile(cleaned))]
    if "report" in state:
        for label, result in zip(["Summary", "Recommendations"], state.report):
            st.subheader(label)
            st.write(result)

with export:
    st.subheader("Download results")
    st.download_button("Cleaned CSV", cleaned.to_csv(index=False), "cleaned.csv", "text/csv")
    log = dict(meta)
    if "features" in state:
        log.update(capped=counts, excluded=protected, output_columns=list(frame.columns))
        st.download_button("Feature CSV", frame.to_csv(index=False), "features.csv", "text/csv")
    st.download_button("Transformation log", json.dumps(log, indent=2), "audit.json", "application/json")
