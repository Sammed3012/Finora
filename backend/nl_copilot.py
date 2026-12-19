"""Privacy-First Local Natural-Language Financial Query Engine.

Executes structured semantic queries entirely locally (zero external LLM calls)
with deterministic pandas/forecast resolution and transparent evidence citations.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

from backend.health_engine import evaluate_affordability
from backend.schemas import AffordabilityRequest


_CATEGORY_ALIASES = {
    "food": "Dining & Food",
    "dining": "Dining & Food",
    "restaurant": "Dining & Food",
    "swiggy": "Dining & Food",
    "zomato": "Dining & Food",
    "coffee": "Dining & Food",
    "grocery": "Groceries",
    "groceries": "Groceries",
    "blinkit": "Groceries",
    "zepto": "Groceries",
    "rent": "Housing & Rent",
    "housing": "Housing & Rent",
    "emi": "Debt & EMI",
    "loan": "Debt & EMI",
    "debt": "Debt & EMI",
    "credit card": "Debt & EMI",
    "subscription": "Subscriptions",
    "subscriptions": "Subscriptions",
    "netflix": "Subscriptions",
    "spotify": "Subscriptions",
    "transport": "Transport & Fuel",
    "uber": "Transport & Fuel",
    "fuel": "Transport & Fuel",
    "travel": "Transport & Fuel",
    "utility": "Utilities & Bills",
    "utilities": "Utilities & Bills",
    "electricity": "Utilities & Bills",
    "internet": "Utilities & Bills",
    "shopping": "Shopping & Lifestyle",
    "amazon": "Shopping & Lifestyle",
    "health": "Healthcare & Insurance",
    "medical": "Healthcare & Insurance",
    "insurance": "Healthcare & Insurance",
    "investment": "Investments & Savings",
    "sip": "Investments & Savings",
    "savings": "Investments & Savings",
    "salary": "Salary & Income",
    "income": "Salary & Income",
}


def _extract_amount(text: str) -> float | None:
    match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lac)?\b", text.lower())
    if not match:
        return None
    num = float(match.group(1).replace(",", ""))
    suffix = match.group(2)
    if suffix == "k":
        num *= 1000.0
    elif suffix in ("lakh", "lac"):
        num *= 100000.0
    return num


def _resolve_timeframe_days(q: str) -> int:
    if "week" in q or "7 day" in q:
        return 7
    if "quarter" in q or "3 month" in q or "90 day" in q:
        return 90
    if "6 month" in q or "half year" in q:
        return 180
    if "year" in q or "12 month" in q or "annual" in q:
        return 365
    return 30


def answer_financial_query(
    query: str,
    df: pd.DataFrame,
    recurring_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
    health_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Parses a natural-language financial question and returns answer + transparent evidence."""
    q = query.strip().lower()
    work = df.copy()
    work["parsed_date"] = pd.to_datetime(work["date"])
    cat_col = "predicted_category" if "predicted_category" in work.columns else "category"
    max_d = work["parsed_date"].max()

    # 1. Affordability / "Can I afford X" query
    if any(kw in q for kw in ["afford", "buy ", "purchase", "new emi", "take a loan"]):
        amt = _extract_amount(q) or 25000.0
        is_emi = "emi" in q or "/mo" in q or "monthly" in q
        req = AffordabilityRequest(
            item_name="Requested Purchase / EMI",
            amount=amt,
            is_monthly_emi=is_emi,
            target_day=10,
            safety_threshold=forecast_info["safety_threshold"],
        )
        res = evaluate_affordability(df, recurring_info, forecast_info, req)
        return {
            "intent": "affordability_check",
            "answer": f"{res['verdict']}. {res['reason']} Best timing: {res['recommended_timing']}.",
            "metrics": {
                "verdict": res["verdict"],
                "post_purchase_p10_min": res["post_purchase_p10_min"],
                "stress_risk_pct": res["post_purchase_stress_pct"],
            },
            "evidence_query": f"90-day Monte Carlo counterfactual with {'EMI' if is_emi else 'one-time'} ₹{amt:,.0f}",
            "supporting_rows": [],
        }

    # 2. Forecast / Stress / Lowest Balance / Runway query
    if any(kw in q for kw in ["lowest", "minimum", "crunch", "stress", "overdraft", "forecast", "balance", "runway", "next month"]):
        radar = forecast_info["stress_radar"]
        cw = radar["crunch_window"]
        cw_msg = (
            f"Crunch window spans {cw['start_date']} to {cw['end_date']} ({cw['days_at_risk']} days, peak stress {cw['peak_stress_pct']}%)."
            if cw
            else "No safety-floor breach is projected."
        )
        next_m = forecast_info["monthly_forecast"][0] if forecast_info["monthly_forecast"] else {}
        return {
            "intent": "cashflow_forecast",
            "answer": (
                f"Your current balance is ₹{forecast_info['current_balance']:,.0f} ({health_info['kpis']['liquidity_runway_days']:.0f}-day runway). "
                f"Over the next {forecast_info['horizon_days']} days, median P50 minimum balance is ₹{radar['projected_min_balance_p50']:,.0f} "
                f"on {radar['min_balance_date']} (worst-case P10: ₹{radar['projected_min_balance_p10']:,.0f}). {cw_msg} "
                f"Safe extra discretionary allowance: ₹{radar['safe_to_spend_extra_daily']:,.0f}/day."
            ),
            "metrics": {
                "current_balance": forecast_info["current_balance"],
                "min_p50": radar["projected_min_balance_p50"],
                "min_p10": radar["projected_min_balance_p10"],
                "next_month_projected_net": next_m.get("projected_net_savings", 0),
            },
            "evidence_query": f"DL Quantile Forecaster ({forecast_info['model_architecture']}) + 300 Monte Carlo paths",
            "supporting_rows": forecast_info["monthly_forecast"][:3],
        }

    # 3. Recurring / Subscriptions / Price Hike query
    if any(kw in q for kw in ["subscription", "recurring", "hike", "creep", "increase", "cancel", "fixed", "bills"]):
        items = recurring_info["recurring_items"]
        hikes = recurring_info["price_hikes_detected"]
        hike_txt = (
            " Price hikes detected: " + "; ".join(f"{h['merchant']} (+{h['hike_pct']}%)" for h in hikes) + "."
            if hikes
            else " No recent subscription price hikes detected."
        )
        top_3 = ", ".join(f"{r['merchant']} (₹{r['monthly_equivalent']:,.0f}/mo)" for r in items[:4])
        return {
            "intent": "recurring_analysis",
            "answer": (
                f"Detected {len(items)} recurring commitments totaling ₹{recurring_info['monthly_fixed_outflow']:,.0f}/mo "
                f"(Subscriptions: ₹{recurring_info['monthly_subscription_outflow']:,.0f}/mo, EMIs: ₹{recurring_info['monthly_emi_outflow']:,.0f}/mo). "
                f"Top commitments: {top_3}.{hike_txt}"
            ),
            "metrics": {
                "monthly_fixed_outflow": recurring_info["monthly_fixed_outflow"],
                "monthly_subscriptions": recurring_info["monthly_subscription_outflow"],
                "hikes_count": len(hikes),
            },
            "evidence_query": "Inter-arrival periodicity clustering across canonicalized debit merchants",
            "supporting_rows": items[:6],
        }

    # 4. Health Score / Financial Health query
    if any(kw in q for kw in ["health", "score", "status", "savings rate", "doing"]):
        k = health_info["kpis"]
        return {
            "intent": "health_overview",
            "answer": (
                f"Your Financial Health Index is {health_info['composite_score']}/100 ({health_info['grade']}). "
                f"True savings rate is {k['net_savings_rate_pct']}% with {k['fixed_commitment_ratio_pct']}% of income locked in fixed bills "
                f"and {k['liquidity_runway_days']:.0f} days of essential liquidity runway."
            ),
            "metrics": health_info["kpis"],
            "evidence_query": "5-pillar composite financial health model",
            "supporting_rows": health_info["sub_scores"],
        }

    # 5. Category / Merchant Spend Lookup (e.g. "How much did I spend on food last month?")
    days = _resolve_timeframe_days(q)
    matched_cat = None
    for alias, cat in _CATEGORY_ALIASES.items():
        if alias in q:
            matched_cat = cat
            break

    window_df = work[work["parsed_date"] > max_d - pd.Timedelta(days=days)]
    if matched_cat:
        sub = window_df[window_df[cat_col] == matched_cat]
        total = float(sub["amount"].sum())
        count = int(len(sub))
        avg_tx = total / count if count else 0.0
        top_txs = sub.sort_values("amount", ascending=False).head(5)[
            ["date", "sanitized_description", "amount", cat_col]
        ].to_dict(orient="records")
        return {
            "intent": "category_spend_lookup",
            "answer": (
                f"Over the last {days} days, you had {count} transactions in '{matched_cat}' "
                f"totaling ₹{total:,.2f} (average ₹{avg_tx:,.0f} per transaction)."
            ),
            "metrics": {"category": matched_cat, "window_days": days, "total": round(total, 2), "count": count},
            "evidence_query": f"FILTER date > { (max_d - pd.Timedelta(days=days)).date() } AND category == '{matched_cat}'",
            "supporting_rows": top_txs,
        }

    # General spending summary fallback
    debits = window_df[window_df["type"].str.lower() == "debit"]
    credits = window_df[window_df["type"].str.lower() == "credit"]
    top_cats = debits.groupby(cat_col)["amount"].sum().sort_values(ascending=False).head(4)
    cat_summary = ", ".join(f"{k}: ₹{v:,.0f}" for k, v in top_cats.items())
    return {
        "intent": "period_summary",
        "answer": (
            f"In the last {days} days, total inflows were ₹{credits['amount'].sum():,.0f} and total outflows were "
            f"₹{debits['amount'].sum():,.0f}. Top spend categories: {cat_summary}."
        ),
        "metrics": {
            "window_days": days,
            "total_inflows": round(float(credits["amount"].sum()), 2),
            "total_outflows": round(float(debits["amount"].sum()), 2),
        },
        "evidence_query": f"AGGREGATE transactions WHERE date > {(max_d - pd.Timedelta(days=days)).date()}",
        "supporting_rows": [
            {"category": k, "total_amount": round(float(v), 2)} for k, v in top_cats.items()
        ],
    }
