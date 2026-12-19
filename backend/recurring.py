"""Recurring Payment & Hidden Subscription Creep Detector (Data Scientist Module).

Canonicalizes noisy merchant descriptions, clusters inter-arrival intervals,
classifies periodicity (Weekly / Bi-weekly / Monthly / Quarterly), and detects
recent subscription price hikes ("creep").
"""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd


_KNOWN_CANONICAL_PATTERNS = [
    ("NETFLIX", r"\bnetflix\b"),
    ("SPOTIFY", r"\bspotify\b"),
    ("CHATGPT PLUS", r"\b(?:openai|chatgpt)\b"),
    ("ICLOUD STORAGE", r"\bicloud\b"),
    ("AMAZON PRIME", r"\bprime\b"),
    ("NOBROKER RENT", r"\b(?:nobroker|landlord|house rent|rent)\b"),
    ("ZERODHA COIN SIP", r"\bzerodha\b"),
    ("GROWW MUTUAL FUND", r"\bgroww\b"),
    ("PPF DEPOSIT", r"\bppf\b"),
    ("HDFC LOAN EMI", r"\b(?:auto loan|personal loan|bajaj finserv|emi)\b"),
    ("CREDIT CARD BILL", r"\b(?:cc pay|cred\.club|card payment|ccbill)\b"),
    ("BNPL SIMPL", r"\b(?:simpl|lazypay|bnpl)\b"),
    ("AIRTEL FIBER", r"\b(?:airtel|jio fiber|broadband|wifi)\b"),
    ("BESCOM ELECTRICITY", r"\b(?:bescom|electricity|tata power)\b"),
    ("HDFC ERGO HEALTH", r"\b(?:hdfc ergo|health ins|lic premium)\b"),
    ("SWIGGY", r"\bswiggy\b"),
    ("ZOMATO", r"\bzomato\b"),
    ("BLINKIT", r"\bblinkit\b"),
    ("ZEPTO", r"\bzepto\b"),
    ("UBER", r"\buber\b"),
]


def canonicalize_merchant(description: str, explicit_merchant: str | None = None) -> str:
    """Extracts a clean canonical merchant identifier from noisy bank text."""
    text = f"{explicit_merchant or ''} {description}".lower()
    for canonical, pattern in _KNOWN_CANONICAL_PATTERNS:
        if re.search(pattern, text):
            return canonical

    if explicit_merchant and str(explicit_merchant).strip() and str(explicit_merchant).lower() != "nan":
        return str(explicit_merchant).strip().upper()

    # Fallback: strip scrubbed tokens & generic payment rail keywords
    cleaned = re.sub(r"\[[A-Z_]+\]", " ", str(description))
    cleaned = re.sub(r"\b(upi|imps|neft|pos|ach|dr|cr|si|bbps|pay|india|pvt|ltd|bill|order)\b", " ", cleaned, flags=re.I)
    tokens = re.findall(r"[A-Za-z]{3,}", cleaned)
    return " ".join(tokens[:2]).upper() if tokens else "UNKNOWN MERCHANT"


def _classify_cadence(median_gap: float, std_gap: float) -> str | None:
    if 5.5 <= median_gap <= 8.5 and std_gap <= 3.0:
        return "Weekly"
    if 12.0 <= median_gap <= 16.5 and std_gap <= 4.0:
        return "Bi-weekly"
    if 26.0 <= median_gap <= 34.0 and std_gap <= 6.0:
        return "Monthly"
    if 82.0 <= median_gap <= 98.0 and std_gap <= 10.0:
        return "Quarterly"
    return None


def detect_recurring_commitments(df: pd.DataFrame) -> Dict[str, Any]:
    """Detects recurring debits/credits, next due dates, monthly commitments, and price hikes."""
    if df.empty:
        return {
            "recurring_items": [],
            "monthly_fixed_outflow": 0.0,
            "monthly_subscription_outflow": 0.0,
            "monthly_emi_outflow": 0.0,
            "price_hikes_detected": [],
        }

    work = df.copy()
    work["parsed_date"] = pd.to_datetime(work["date"])
    work["canonical_merchant"] = [
        canonicalize_merchant(d, m if "merchant" in work.columns else None)
        for d, m in zip(work["description"].astype(str), work["merchant"] if "merchant" in work.columns else [None] * len(work))
    ]
    cat_col = "predicted_category" if "predicted_category" in work.columns else "category"
    max_date = work["parsed_date"].max()

    recurring_items: List[Dict[str, Any]] = []
    price_hikes: List[Dict[str, Any]] = []

    debits = work[work["type"].astype(str).str.lower() == "debit"].sort_values("parsed_date")
    for merchant, grp in debits.groupby("canonical_merchant"):
        if len(grp) < 3:
            continue

        # Collapse same-day duplicate postings if any
        daily = grp.groupby("parsed_date", as_index=False).agg({"amount": "sum", cat_col: "first"})
        if len(daily) < 3:
            continue

        gaps = daily["parsed_date"].diff().dt.days.dropna().to_numpy(dtype=float)
        if len(gaps) < 2:
            continue

        med_gap = float(np.median(gaps))
        std_gap = float(np.std(gaps))
        cadence = _classify_cadence(med_gap, std_gap)
        if cadence is None:
            continue

        amounts = daily["amount"].to_numpy(dtype=float)
        med_amt = float(np.median(amounts))
        cv_amt = float(np.std(amounts) / med_amt) if med_amt > 0 else 1.0

        # Allow variable utilities (higher CV) if gap regularity is tight, otherwise require stable amount
        cat_mode = str(daily[cat_col].mode().iloc[0])
        if cv_amt > 0.45 and cat_mode not in ("Utilities & Bills", "Debt & EMI"):
            continue

        last_date = daily["parsed_date"].max()
        # Only count as active if seen recently within 1.8x cadence
        if (max_date - last_date).days > max(45, int(med_gap * 1.8)):
            continue

        last_amt = float(amounts[-1])
        baseline_amt = float(np.median(amounts[:-3])) if len(amounts) >= 5 else float(np.median(amounts[:-1]))
        hike_pct = ((last_amt - baseline_amt) / baseline_amt * 100.0) if baseline_amt > 0 else 0.0
        has_hike = hike_pct >= 12.0 and cat_mode in ("Subscriptions", "Utilities & Bills", "Housing & Rent")

        next_due = (last_date + timedelta(days=round(med_gap))).date().isoformat()
        freq_mult = {"Weekly": 4.33, "Bi-weekly": 2.17, "Monthly": 1.0, "Quarterly": 1 / 3.0}[cadence]
        monthly_equiv = round(last_amt * freq_mult, 2)

        kind = (
            "Subscription"
            if cat_mode == "Subscriptions"
            else "Debt / EMI"
            if cat_mode == "Debt & EMI"
            else "Investment SIP"
            if cat_mode == "Investments & Savings"
            else "Essential Fixed"
        )

        item = {
            "merchant": merchant,
            "category": cat_mode,
            "kind": kind,
            "cadence": cadence,
            "typical_day": int(round(float(np.median(daily["parsed_date"].dt.day)))),
            "avg_amount": round(med_amt, 2),
            "latest_amount": round(last_amt, 2),
            "monthly_equivalent": monthly_equiv,
            "annual_cost": round(monthly_equiv * 12.0, 2),
            "occurrences": int(len(daily)),
            "last_charged": last_date.date().isoformat(),
            "next_expected_date": next_due,
            "regularity_score": round(max(0.5, min(0.99, 1.0 - (std_gap / max(med_gap, 1.0)))), 2),
            "price_hike_pct": round(hike_pct, 1) if has_hike else 0.0,
        }
        recurring_items.append(item)

        if has_hike:
            price_hikes.append({
                "merchant": merchant,
                "previous_amount": round(baseline_amt, 2),
                "current_amount": round(last_amt, 2),
                "hike_pct": round(hike_pct, 1),
                "annual_impact": round((last_amt - baseline_amt) * 12.0, 2),
            })

    recurring_items.sort(key=lambda x: x["monthly_equivalent"], reverse=True)

    monthly_fixed = round(sum(r["monthly_equivalent"] for r in recurring_items if r["kind"] != "Investment SIP"), 2)
    monthly_subs = round(sum(r["monthly_equivalent"] for r in recurring_items if r["kind"] == "Subscription"), 2)
    monthly_emi = round(sum(r["monthly_equivalent"] for r in recurring_items if r["kind"] == "Debt / EMI"), 2)

    return {
        "recurring_items": recurring_items,
        "monthly_fixed_outflow": monthly_fixed,
        "monthly_subscription_outflow": monthly_subs,
        "monthly_emi_outflow": monthly_emi,
        "price_hikes_detected": price_hikes,
    }
