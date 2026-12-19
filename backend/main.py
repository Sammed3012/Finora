"""FastAPI Backend for FinPulse AI — Privacy-First Personal Financial Health & Cash-Flow Copilot."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.categorizer import TransactionCategorizer, load_or_train_categorizer
from backend.data_generator import PERSONA_METADATA, ensure_all_datasets
from backend.forecaster import run_cashflow_forecast
from backend.health_engine import compute_financial_health, evaluate_affordability
from backend.nl_copilot import answer_financial_query
from backend.recurring import detect_recurring_commitments
from backend.schemas import AffordabilityRequest, CategorizeRequest, NLQueryRequest, WhatIfRequest
from backend.simulator import run_what_if_simulation

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATHS = ensure_all_datasets(BASE_DIR)
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CATEGORIZER: TransactionCategorizer = load_or_train_categorizer(DATA_PATHS["benchmark"], ARTIFACTS_DIR)

# In-memory store for user-uploaded custom CSV datasets (100% local, never persisted externally)
CUSTOM_STORE: Dict[str, pd.DataFrame] = {}

ASSUMPTIONS_AND_LIMITATIONS: Dict[str, Any] = {
    "key_assumptions": [
        "All processing (PII redaction, ML categorization, DL forecasting, and NL query execution) executes 100% locally on-device with zero third-party API calls.",
        "Recurring commitment detection assumes a merchant appears at least 3 times with regular weekly/bi-weekly/monthly/quarterly inter-arrival spacing.",
        "Monte Carlo liquidity stress testing assumes discretionary spend uncertainty follows the DL GRU [P10, P50, P90] quantile envelope and steady/lumpy income regime inferred from historical inflows.",
        "Savings rate treats 'Investments & Savings' outflows (SIPs, PPF) as wealth accumulation rather than consumption burn.",
    ],
    "known_limitations": [
        "Multi-account aggregation (e.g., separate savings + credit card statements with internal transfers) is simplified into a single consolidated ledger; self-transfers should be tagged before upload.",
        "Sudden unprecedented life events (job loss, medical emergency) outside historical variance are modeled via the What-If Simulator rather than predicted autonomously.",
        "Natural-language copilot uses deterministic local intent/entity parsing for privacy and auditability; highly idiomatic multi-hop conversational phrasing may require phrasing around spending, forecast, recurring, health, or affordability.",
        "Built-in persona datasets are synthetically generated benchmarks calibrated to realistic Indian FinTech payment rails (UPI, NEFT, IMPS, ACH/ECS) for reproducible demonstration.",
    ],
}

app = FastAPI(
    title="FinPulse AI — Personal Financial Health & Cash-Flow Copilot",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_persona_df(persona_id: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if persona_id == "custom":
        if "custom" not in CUSTOM_STORE:
            raise HTTPException(status_code=404, detail="No custom CSV uploaded yet.")
        meta = {
            "id": "custom",
            "name": "Uploaded Statement",
            "role": "Custom User CSV (On-Device Session)",
            "summary": "Live user-uploaded bank ledger scrubbed and analyzed locally.",
        }
        return CUSTOM_STORE["custom"].copy(), meta

    if persona_id not in PERSONA_METADATA:
        raise HTTPException(status_code=404, detail=f"Unknown persona '{persona_id}'")
    df = pd.read_csv(DATA_PATHS[persona_id])
    return df, PERSONA_METADATA[persona_id]


def _analyze_ledger(
    raw_df: pd.DataFrame,
    meta: Dict[str, Any],
    horizon_days: int = 60,
    safety_threshold: float = 10000.0,
) -> Dict[str, Any]:
    categorized = CATEGORIZER.predict_df(raw_df)
    privacy_audit = categorized.attrs.get("privacy_audit", {})
    recurring_info = detect_recurring_commitments(categorized)
    forecast_info = run_cashflow_forecast(
        df=categorized,
        recurring_info=recurring_info,
        horizon_days=horizon_days,
        safety_threshold=safety_threshold,
    )
    health_info = compute_financial_health(categorized, recurring_info, forecast_info)

    work = categorized.copy()
    work["parsed_date"] = pd.to_datetime(work["date"])
    work["ym"] = work["parsed_date"].dt.strftime("%Y-%m")
    debits = work[work["type"].str.lower() == "debit"]
    credits = work[work["type"].str.lower() == "credit"]

    # Monthly historical summary (last 12 months)
    m_inc = credits.groupby("ym")["amount"].sum()
    m_exp = debits.groupby("ym")["amount"].sum()
    months = sorted(set(m_inc.index).union(set(m_exp.index)))[-12:]
    monthly_history = [
        {
            "month": m,
            "income": round(float(m_inc.get(m, 0.0)), 2),
            "expense": round(float(m_exp.get(m, 0.0)), 2),
            "net": round(float(m_inc.get(m, 0.0)) - float(m_exp.get(m, 0.0)), 2),
        }
        for m in months
    ]

    # Category breakdown (last 30 days & 90 days)
    max_d = work["parsed_date"].max()
    d30 = debits[debits["parsed_date"] > max_d - pd.Timedelta(days=30)]
    cat_30 = d30.groupby("predicted_category")["amount"].sum().sort_values(ascending=False)
    total_30 = float(cat_30.sum()) or 1.0
    category_breakdown = [
        {
            "category": cat,
            "amount": round(float(amt), 2),
            "share_pct": round(float(amt) / total_30 * 100.0, 1),
        }
        for cat, amt in cat_30.items()
    ]

    # Categorization agreement rate if ground-truth label exists (benchmark demo)
    cat_eval = None
    if "category" in work.columns:
        acc = float((work["category"] == work["predicted_category"]).mean())
        cat_eval = round(acc, 4)

    recent_txs = (
        work.sort_values("parsed_date", ascending=False)
        .head(150)[
            [
                "date",
                "sanitized_description",
                "amount",
                "type",
                "predicted_category",
                "confidence",
                "needs_review",
                "explanation_tokens",
                "balance",
            ]
        ]
        .fillna({"balance": 0.0})
        .to_dict(orient="records")
    )

    return {
        "persona": meta,
        "transaction_count": int(len(work)),
        "date_range": {
            "start": work["parsed_date"].min().date().isoformat(),
            "end": work["parsed_date"].max().date().isoformat(),
        },
        "privacy_audit": privacy_audit,
        "health": health_info,
        "recurring": recurring_info,
        "forecast": forecast_info,
        "monthly_history": monthly_history,
        "category_breakdown": category_breakdown,
        "transactions": recent_txs,
        "persona_categorization_accuracy": cat_eval,
        "model_metrics": {
            "categorizer": CATEGORIZER.metrics,
            "forecaster": {
                "architecture": forecast_info["model_architecture"],
                "validation": forecast_info["validation_metrics"],
            },
        },
        "assumptions_and_limitations": ASSUMPTIONS_AND_LIMITATIONS,
    }


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "categorizer_trained": CATEGORIZER.is_trained,
        "categorizer_accuracy": CATEGORIZER.metrics.get("accuracy"),
        "personas_available": list(PERSONA_METADATA.keys()),
    }


@app.get("/api/personas")
def list_personas() -> Dict[str, Any]:
    items = list(PERSONA_METADATA.values())
    if "custom" in CUSTOM_STORE:
        items.append({
            "id": "custom",
            "name": "Uploaded Statement",
            "role": "Custom User CSV (On-Device Session)",
            "summary": f"{len(CUSTOM_STORE['custom'])} locally scrubbed transactions.",
        })
    return {"personas": items}


@app.get("/api/dashboard/{persona_id}")
def get_dashboard(persona_id: str, horizon_days: int = 60, safety_threshold: float = 10000.0) -> Dict[str, Any]:
    horizon_days = max(14, min(180, horizon_days))
    df, meta = _load_persona_df(persona_id)
    return _analyze_ledger(df, meta, horizon_days=horizon_days, safety_threshold=safety_threshold)


@app.post("/api/upload-csv")
async def upload_csv(
    file: UploadFile = File(...),
    starting_balance: float = Form(50000.0),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    # Flexible column mapping
    col_map = {c.lower().strip(): c for c in df.columns}
    date_col = col_map.get("date") or col_map.get("transaction date") or col_map.get("txn_date")
    desc_col = col_map.get("description") or col_map.get("narration") or col_map.get("particulars") or col_map.get("details")
    amt_col = col_map.get("amount") or col_map.get("amt")
    type_col = col_map.get("type") or col_map.get("dr/cr") or col_map.get("txn_type")
    bal_col = col_map.get("balance") or col_map.get("closing_balance")

    if not date_col or not desc_col or not amt_col:
        raise HTTPException(
            status_code=400,
            detail="CSV must include date, description/narration, and amount columns.",
        )

    norm = pd.DataFrame()
    norm["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date.astype(str)
    norm["description"] = df[desc_col].astype(str)
    raw_amt = pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0)

    if type_col:
        t_series = df[type_col].astype(str).str.lower().str.strip()
        norm["type"] = t_series.map(lambda v: "credit" if v in ("credit", "cr", "c", "inflow", "deposit") else "debit")
        norm["amount"] = raw_amt.abs()
    else:
        norm["type"] = raw_amt.map(lambda v: "credit" if v >= 0 else "debit")
        norm["amount"] = raw_amt.abs()

    norm = norm[norm["date"] != "NaT"].sort_values("date").reset_index(drop=True)
    if len(norm) < 10:
        raise HTTPException(status_code=400, detail="Please provide at least 10 valid transaction rows.")

    if bal_col and col_map.get(bal_col.lower()):
        norm["balance"] = pd.to_numeric(df[bal_col], errors="coerce").ffill().fillna(starting_balance)
    else:
        bal = starting_balance
        bals = []
        for _, r in norm.iterrows():
            bal += float(r["amount"]) if r["type"] == "credit" else -float(r["amount"])
            bals.append(round(bal, 2))
        norm["balance"] = bals

    CUSTOM_STORE["custom"] = norm
    meta = {
        "id": "custom",
        "name": file.filename or "Uploaded Statement",
        "role": "Custom User CSV (On-Device Session)",
        "summary": f"{len(norm)} transactions scrubbed and analyzed locally.",
    }
    return _analyze_ledger(norm, meta)


@app.post("/api/what-if")
def post_what_if(req: WhatIfRequest) -> Dict[str, Any]:
    df, _ = _load_persona_df(req.persona_id)
    categorized = CATEGORIZER.predict_df(df)
    recurring_info = detect_recurring_commitments(categorized)
    return run_what_if_simulation(categorized, recurring_info, req)


@app.post("/api/affordability")
def post_affordability(req: AffordabilityRequest) -> Dict[str, Any]:
    df, _ = _load_persona_df(req.persona_id)
    categorized = CATEGORIZER.predict_df(df)
    recurring_info = detect_recurring_commitments(categorized)
    baseline = run_cashflow_forecast(categorized, recurring_info, horizon_days=90, safety_threshold=req.safety_threshold)
    return evaluate_affordability(categorized, recurring_info, baseline, req)


@app.post("/api/nl-query")
def post_nl_query(req: NLQueryRequest) -> Dict[str, Any]:
    df, _ = _load_persona_df(req.persona_id)
    categorized = CATEGORIZER.predict_df(df)
    recurring_info = detect_recurring_commitments(categorized)
    forecast_info = run_cashflow_forecast(categorized, recurring_info, horizon_days=60, safety_threshold=10000.0)
    health_info = compute_financial_health(categorized, recurring_info, forecast_info)
    return answer_financial_query(req.query, categorized, recurring_info, forecast_info, health_info)


@app.post("/api/categorize")
def post_categorize(req: CategorizeRequest) -> Dict[str, Any]:
    n = len(req.descriptions)
    amounts = req.amounts if req.amounts and len(req.amounts) == n else [500.0] * n
    types = req.types if req.types and len(req.types) == n else ["debit"] * n
    df = pd.DataFrame({
        "date": ["2026-12-10"] * n,
        "description": req.descriptions,
        "amount": amounts,
        "type": types,
    })
    res = CATEGORIZER.predict_df(df)
    return {
        "privacy_audit": res.attrs.get("privacy_audit", {}),
        "predictions": res[
            ["sanitized_description", "predicted_category", "confidence", "needs_review", "explanation_tokens"]
        ].to_dict(orient="records"),
    }


@app.get("/api/model-lab")
def get_model_lab() -> Dict[str, Any]:
    return {
        "categorizer_metrics": CATEGORIZER.metrics,
        "assumptions_and_limitations": ASSUMPTIONS_AND_LIMITATIONS,
    }


# Serve built React frontend if present
_FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
