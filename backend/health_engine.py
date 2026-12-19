"""Financial Health Indicators, Personalized Alerts, and Affordability Verdict (USP 3)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.forecaster import run_cashflow_forecast
from backend.schemas import AffordabilityRequest


def compute_financial_health(
    df: pd.DataFrame,
    recurring_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Computes an explainable 0-100 Financial Health Index across 5 transparent dimensions."""
    work = df.copy()
    work["parsed_date"] = pd.to_datetime(work["date"])
    work["ym"] = work["parsed_date"].dt.to_period("M")
    cat_col = "predicted_category" if "predicted_category" in work.columns else "category"

    is_credit = work["type"].astype(str).str.lower() == "credit"
    credits = work[is_credit]
    debits = work[~is_credit]

    monthly_inc = credits.groupby("ym")["amount"].sum()
    monthly_exp = debits.groupby("ym")["amount"].sum()
    all_months = sorted(set(monthly_inc.index).union(set(monthly_exp.index)))

    inc_vals = np.array([float(monthly_inc.get(m, 0.0)) for m in all_months], dtype=float)
    exp_vals = np.array([float(monthly_exp.get(m, 0.0)) for m in all_months], dtype=float)

    avg_inc = float(np.mean(inc_vals)) if len(inc_vals) else 0.0
    avg_exp = float(np.mean(exp_vals)) if len(exp_vals) else 0.0

    # Treat Investments & Savings separately from consumption expense for savings rate!
    invest_monthly = debits[debits[cat_col] == "Investments & Savings"].groupby("ym")["amount"].sum()
    avg_invest = float(np.mean([float(invest_monthly.get(m, 0.0)) for m in all_months])) if all_months else 0.0
    consumption_exp = max(1.0, avg_exp - avg_invest)

    current_bal = float(forecast_info["current_balance"])
    daily_burn = consumption_exp / 30.0
    runway_days = round(max(0.0, current_bal / max(daily_burn, 1.0)), 1)

    # 1. Liquidity Runway (0-100): 90+ days = 100
    liquidity_score = round(min(100.0, (runway_days / 90.0) * 100.0), 1)

    # 2. Savings & Cash-Flow Velocity (0-100): (Income - Consumption) / Income >= 35% -> 100
    savings_rate = ((avg_inc - consumption_exp) / avg_inc) if avg_inc > 0 else 0.0
    savings_score = round(max(0.0, min(100.0, (savings_rate / 0.35) * 100.0)), 1)

    # 3. Fixed Commitment & Debt Burden (0-100): lower fixed/income ratio is better
    monthly_fixed = float(recurring_info.get("monthly_fixed_outflow", 0.0))
    fixed_ratio = (monthly_fixed / avg_inc) if avg_inc > 0 else 1.0
    commitment_score = round(max(0.0, min(100.0, (1.0 - max(0.0, fixed_ratio - 0.25) / 0.65) * 100.0)), 1)

    # 4. Income Stability (0-100): 1 - CV
    inc_cv = float(np.std(inc_vals) / np.mean(inc_vals)) if len(inc_vals) > 1 and np.mean(inc_vals) > 0 else 0.5
    stability_score = round(max(0.0, min(100.0, (1.0 - min(1.0, inc_cv)) * 100.0)), 1)

    # 5. Forecast Stress Resilience (0-100): inverse of max P10 stress prob
    max_stress = float(forecast_info["stress_radar"]["max_stress_probability_pct"])
    resilience_score = round(max(0.0, 100.0 - max_stress), 1)

    composite = round(
        0.25 * liquidity_score
        + 0.25 * savings_score
        + 0.20 * commitment_score
        + 0.10 * stability_score
        + 0.20 * resilience_score,
        1,
    )

    grade = (
        "Thriving"
        if composite >= 78
        else "Stable"
        if composite >= 60
        else "Strained"
        if composite >= 42
        else "High Stress"
    )

    # Category spend anomaly detection (last 30d vs prior 90d baseline)
    max_d = work["parsed_date"].max()
    recent_30 = debits[debits["parsed_date"] > max_d - pd.Timedelta(days=30)]
    prior_90 = debits[
        (debits["parsed_date"] <= max_d - pd.Timedelta(days=30))
        & (debits["parsed_date"] > max_d - pd.Timedelta(days=120))
    ]
    r30_cat = recent_30.groupby(cat_col)["amount"].sum()
    p90_cat = prior_90.groupby(cat_col)["amount"].sum() / 3.0

    category_spikes: List[Dict[str, Any]] = []
    for cat_name, recent_amt in r30_cat.items():
        if cat_name in ("Housing & Rent", "Investments & Savings", "Debt & EMI"):
            continue
        base_amt = float(p90_cat.get(cat_name, 0.0))
        if base_amt >= 500.0:
            pct_chg = ((float(recent_amt) - base_amt) / base_amt) * 100.0
            if pct_chg >= 22.0:
                category_spikes.append({
                    "category": cat_name,
                    "recent_30d": round(float(recent_amt), 2),
                    "baseline_30d": round(base_amt, 2),
                    "spike_pct": round(pct_chg, 1),
                })
    category_spikes.sort(key=lambda x: x["spike_pct"], reverse=True)

    # Personalized Proactive Alerts with Evidence
    alerts: List[Dict[str, Any]] = []
    radar = forecast_info["stress_radar"]
    if radar["max_overdraft_probability_pct"] >= 15.0:
        alerts.append({
            "id": "overdraft-risk",
            "severity": "critical",
            "title": f"Overdraft Risk Detected ({radar['max_overdraft_probability_pct']}% probability)",
            "message": (
                f"Worst-case P10 balance dips to ₹{radar['projected_min_balance_p10']:,.0f} on "
                f"{radar['worst_case_date']} due to clustered fixed commitments before next inflow."
            ),
            "metric_badge": f"P10 Min: ₹{radar['projected_min_balance_p10']:,.0f}",
            "action": "Defer discretionary purchases or test cutting non-essentials in What-If Simulator.",
        })
    elif radar["crunch_window"] is not None:
        cw = radar["crunch_window"]
        alerts.append({
            "id": "liquidity-crunch",
            "severity": "warning",
            "title": f"Liquidity Buffer Breach Likely ({cw['start_date']} to {cw['end_date']})",
            "message": (
                f"Balance has a {cw['peak_stress_pct']}% probability of dropping below your "
                f"₹{forecast_info['safety_threshold']:,.0f} safety floor across {cw['days_at_risk']} days."
            ),
            "metric_badge": f"{cw['days_at_risk']}d Crunch Window",
            "action": "Keep daily discretionary spend below your baseline until next salary credit.",
        })

    for hike in recurring_info.get("price_hikes_detected", []):
        alerts.append({
            "id": f"hike-{hike['merchant']}",
            "severity": "warning",
            "title": f"Subscription Creep: {hike['merchant']} +{hike['hike_pct']}%",
            "message": (
                f"Recent charge jumped from ₹{hike['previous_amount']:,.0f} to ₹{hike['current_amount']:,.0f} "
                f"(+₹{hike['annual_impact']:,.0f}/yr)."
            ),
            "metric_badge": f"+₹{hike['annual_impact']:,.0f}/yr",
            "action": f"Review whether to keep or cancel {hike['merchant']} in What-If tab.",
        })

    for spike in category_spikes[:2]:
        alerts.append({
            "id": f"spike-{spike['category']}",
            "severity": "info",
            "title": f"Spending Surge in {spike['category']} (+{spike['spike_pct']}%)",
            "message": (
                f"Last 30 days totaled ₹{spike['recent_30d']:,.0f} vs ₹{spike['baseline_30d']:,.0f} "
                f"90-day monthly average."
            ),
            "metric_badge": f"+{spike['spike_pct']}% vs avg",
            "action": f"Try trimming {spike['category']} by 25% in the What-If simulator.",
        })

    if fixed_ratio > 0.60:
        alerts.append({
            "id": "high-dti",
            "severity": "critical",
            "title": f"High Fixed-Commitment Burden ({round(fixed_ratio * 100, 1)}% of income)",
            "message": (
                f"Recurring rent, EMIs, and bills consume ₹{monthly_fixed:,.0f}/mo out of "
                f"₹{avg_inc:,.0f}/mo average income, leaving thin shock absorption."
            ),
            "metric_badge": f"{round(fixed_ratio * 100)}% Fixed Load",
            "action": "Avoid taking new EMIs or BNPL obligations until existing loans clear.",
        })

    if not alerts:
        alerts.append({
            "id": "healthy-status",
            "severity": "positive",
            "title": "Healthy Cash-Flow Trajectory",
            "message": (
                f"No liquidity crunch projected over the next {forecast_info['horizon_days']} days. "
                f"You have ₹{radar['safe_to_spend_extra_daily']:,.0f}/day safe discretionary headroom."
            ),
            "metric_badge": f"{runway_days:.0f}d Runway",
            "action": "Consider sweeping surplus into your automated SIP / emergency reserve.",
        })

    return {
        "composite_score": composite,
        "grade": grade,
        "kpis": {
            "avg_monthly_income": round(avg_inc, 2),
            "avg_monthly_expense": round(avg_exp, 2),
            "avg_monthly_investment": round(avg_invest, 2),
            "net_savings_rate_pct": round(savings_rate * 100.0, 1),
            "fixed_commitment_ratio_pct": round(fixed_ratio * 100.0, 1),
            "liquidity_runway_days": runway_days,
            "current_balance": round(current_bal, 2),
        },
        "sub_scores": [
            {"name": "Liquidity Runway", "score": liquidity_score, "detail": f"{runway_days:.0f} days of essential burn"},
            {"name": "Savings Velocity", "score": savings_score, "detail": f"{round(savings_rate * 100, 1)}% true net savings rate"},
            {"name": "Commitment Burden", "score": commitment_score, "detail": f"{round(fixed_ratio * 100, 1)}% income locked in fixed bills"},
            {"name": "Income Stability", "score": stability_score, "detail": f"Income CV: {round(inc_cv, 2)}"},
            {"name": "Stress Resilience", "score": resilience_score, "detail": f"{max_stress:.1f}% peak crunch risk"},
        ],
        "category_spikes": category_spikes,
        "alerts": alerts,
    }


def evaluate_affordability(
    df: pd.DataFrame,
    recurring_info: Dict[str, Any],
    baseline_forecast: Dict[str, Any],
    req: AffordabilityRequest,
) -> Dict[str, Any]:
    """USP 3: Affordability & Life-Event Copilot ('Can I Afford This?')."""
    sim_forecast = run_cashflow_forecast(
        df=df,
        recurring_info=recurring_info,
        horizon_days=90,
        safety_threshold=req.safety_threshold,
        one_time_expense_amount=0.0 if req.is_monthly_emi else req.amount,
        one_time_expense_day=req.target_day,
        new_monthly_emi=req.amount if req.is_monthly_emi else 0.0,
    )

    sim_radar = sim_forecast["stress_radar"]
    base_radar = baseline_forecast["stress_radar"]
    p10_min = float(sim_radar["projected_min_balance_p10"])
    p50_min = float(sim_radar["projected_min_balance_p50"])
    stress_pct = float(sim_radar["max_stress_probability_pct"])
    overdraft_pct = float(sim_radar["max_overdraft_probability_pct"])

    if overdraft_pct >= 15.0 or p10_min < 0:
        verdict = "RED — Not Affordable Now"
        status = "red"
        reason = (
            f"Adding {'₹' + f'{req.amount:,.0f}/mo EMI' if req.is_monthly_emi else '₹' + f'{req.amount:,.0f} purchase'} "
            f"pushes your worst-case P10 balance to ₹{p10_min:,.0f} ({overdraft_pct}% overdraft risk)."
        )
    elif p10_min < req.safety_threshold or stress_pct >= 30.0:
        verdict = "AMBER — Proceed With Caution"
        status = "amber"
        reason = (
            f"Median P50 balance stays positive (min ₹{p50_min:,.0f}), but worst-case P10 dips to "
            f"₹{p10_min:,.0f}, breaching your ₹{req.safety_threshold:,.0f} buffer."
        )
    else:
        verdict = "GREEN — Safely Affordable"
        status = "green"
        reason = (
            f"Even in the 10th-percentile downside scenario, your balance stays at ₹{p10_min:,.0f} "
            f"(above your ₹{req.safety_threshold:,.0f} safety floor)."
        )

    # Recommend best day inside 90d window (day with highest P10 balance)
    best_day = max(baseline_forecast["daily_forecast"], key=lambda d: d["balance_p10"])

    return {
        "item_name": req.item_name,
        "amount": req.amount,
        "is_monthly_emi": req.is_monthly_emi,
        "verdict": verdict,
        "status": status,
        "reason": reason,
        "baseline_p10_min": base_radar["projected_min_balance_p10"],
        "post_purchase_p10_min": p10_min,
        "post_purchase_p50_min": p50_min,
        "post_purchase_stress_pct": stress_pct,
        "recommended_timing": f"{best_day['date']} (highest P10 buffer: ₹{best_day['balance_p10']:,.0f})",
        "daily_comparison": [
            {
                "date": b["date"],
                "baseline_p50": b["balance_p50"],
                "simulated_p50": s["balance_p50"],
                "simulated_p10": s["balance_p10"],
            }
            for b, s in zip(baseline_forecast["daily_forecast"], sim_forecast["daily_forecast"][: len(baseline_forecast["daily_forecast"])])
        ],
    }
