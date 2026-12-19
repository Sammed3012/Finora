"""What-If Counterfactual Cash-Flow Simulation Engine."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from backend.forecaster import run_cashflow_forecast
from backend.health_engine import compute_financial_health
from backend.schemas import WhatIfRequest


def run_what_if_simulation(
    df: pd.DataFrame,
    recurring_info: Dict[str, Any],
    req: WhatIfRequest,
) -> Dict[str, Any]:
    """Compares Baseline vs. Counterfactual scenario across cash flow, stress, and health score."""
    baseline = run_cashflow_forecast(
        df=df,
        recurring_info=recurring_info,
        horizon_days=req.horizon_days,
        safety_threshold=req.safety_threshold,
    )
    base_health = compute_financial_health(df, recurring_info, baseline)

    simulated = run_cashflow_forecast(
        df=df,
        recurring_info=recurring_info,
        horizon_days=req.horizon_days,
        safety_threshold=req.safety_threshold,
        cancel_merchants=req.cancel_merchants,
        category_adjustments=req.category_adjustments,
        income_change_pct=req.income_change_pct,
        one_time_expense_amount=req.one_time_expense_amount,
        one_time_expense_day=req.one_time_expense_day,
        new_monthly_emi=req.new_monthly_emi,
    )

    # Adjust recurring_info copy for health recomputation
    cancel_set = {m.upper() for m in req.cancel_merchants}
    sim_rec_items = [r for r in recurring_info["recurring_items"] if r["merchant"].upper() not in cancel_set]
    sim_rec_info = {
        **recurring_info,
        "recurring_items": sim_rec_items,
        "monthly_fixed_outflow": round(
            sum(r["monthly_equivalent"] for r in sim_rec_items if r["kind"] != "Investment SIP") + req.new_monthly_emi,
            2,
        ),
    }
    sim_health = compute_financial_health(df, sim_rec_info, simulated)

    base_end = baseline["daily_forecast"][-1]["balance_p50"]
    sim_end = simulated["daily_forecast"][-1]["balance_p50"]

    comparison = [
        {
            "date": b["date"],
            "baseline_p50": b["balance_p50"],
            "baseline_p10": b["balance_p10"],
            "simulated_p50": s["balance_p50"],
            "simulated_p10": s["balance_p10"],
            "simulated_p90": s["balance_p90"],
        }
        for b, s in zip(baseline["daily_forecast"], simulated["daily_forecast"])
    ]

    return {
        "horizon_days": req.horizon_days,
        "baseline_end_balance": round(base_end, 2),
        "simulated_end_balance": round(sim_end, 2),
        "net_horizon_impact": round(sim_end - base_end, 2),
        "baseline_min_p10": baseline["stress_radar"]["projected_min_balance_p10"],
        "simulated_min_p10": simulated["stress_radar"]["projected_min_balance_p10"],
        "baseline_stress_pct": baseline["stress_radar"]["max_stress_probability_pct"],
        "simulated_stress_pct": simulated["stress_radar"]["max_stress_probability_pct"],
        "baseline_health_score": base_health["composite_score"],
        "simulated_health_score": sim_health["composite_score"],
        "health_score_delta": round(sim_health["composite_score"] - base_health["composite_score"], 1),
        "comparison_series": comparison,
    }
