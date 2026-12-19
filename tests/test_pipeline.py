"""End-to-end test suite for FinPulse AI backend, ML/DL models, USPs, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app
from backend.privacy import scrub_pii


client = TestClient(app)


def test_privacy_scrubber_masks_pii() -> None:
    raw = "UPI/918273645/aarav.m@okaxis/SWIGGY CARD 4111222233334444 XX4821 +919876543210"
    res = scrub_pii(raw)
    assert "aarav.m@okaxis" not in res.sanitized_text
    assert "4111222233334444" not in res.sanitized_text
    assert "XX4821" not in res.sanitized_text
    assert "9876543210" not in res.sanitized_text
    assert res.total_redacted >= 4


def test_health_and_personas() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["categorizer_trained"] is True
    assert body["categorizer_accuracy"] >= 0.92

    p = client.get("/api/personas")
    assert p.status_code == 200
    ids = {item["id"] for item in p.json()["personas"]}
    assert {"aarav", "priya", "rohan", "meera"}.issubset(ids)


def test_dashboard_aarav_recurring_and_hikes() -> None:
    r = client.get("/api/dashboard/aarav?horizon_days=60&safety_threshold=10000")
    assert r.status_code == 200
    data = r.json()
    assert data["privacy_audit"]["total_pii_masked"] > 0
    assert data["health"]["composite_score"] > 50
    hikes = data["recurring"]["price_hikes_detected"]
    hiked_merchants = {h["merchant"] for h in hikes}
    assert "NETFLIX" in hiked_merchants or "SPOTIFY" in hiked_merchants

    # Check quantile ordering in DL forecast
    for day in data["forecast"]["daily_forecast"]:
        assert day["balance_p10"] <= day["balance_p50"] <= day["balance_p90"]


def test_dashboard_rohan_stress_detection() -> None:
    r = client.get("/api/dashboard/rohan?horizon_days=60&safety_threshold=10000")
    assert r.status_code == 200
    data = r.json()
    radar = data["forecast"]["stress_radar"]
    assert radar["max_stress_probability_pct"] > 10.0
    assert len(data["health"]["alerts"]) >= 1


def test_what_if_simulation_improves_balance() -> None:
    r = client.post(
        "/api/what-if",
        json={
            "persona_id": "rohan",
            "horizon_days": 60,
            "cancel_merchants": ["NETFLIX", "SPOTIFY"],
            "category_adjustments": {"Dining & Food": -40},
            "income_change_pct": 10.0,
            "safety_threshold": 10000.0,
        },
    )
    assert r.status_code == 200
    sim = r.json()
    assert sim["net_horizon_impact"] > 0
    assert sim["simulated_end_balance"] > sim["baseline_end_balance"]


def test_affordability_verdict_differentiates() -> None:
    r_meera = client.post(
        "/api/affordability",
        json={"persona_id": "meera", "item_name": "Laptop", "amount": 45000, "is_monthly_emi": False},
    )
    assert r_meera.status_code == 200
    assert r_meera.json()["status"] == "green"

    r_rohan = client.post(
        "/api/affordability",
        json={"persona_id": "rohan", "item_name": "Bike EMI", "amount": 15000, "is_monthly_emi": True},
    )
    assert r_rohan.status_code == 200
    assert r_rohan.json()["status"] in ("amber", "red")


def test_nl_copilot_queries() -> None:
    for q in [
        "How much did I spend on food last month?",
        "Which subscriptions increased in price?",
        "When is my lowest balance next month?",
        "Can I afford a 35000 phone?",
    ]:
        r = client.post("/api/nl-query", json={"persona_id": "aarav", "query": q})
        assert r.status_code == 200
        res = r.json()
        assert len(res["answer"]) > 20
        assert "evidence_query" in res


def test_custom_csv_upload() -> None:
    csv_lines = [
        "date,description,amount,type",
        "2026-10-01,NEFT CR SALARY PAYROLL 1001,90000,credit",
        "2026-10-03,UPI/111222/nobroker@okhdfc/RENT,20000,debit",
        "2026-10-05,NETFLIX.COM*8812 MUMBAI,649,debit",
        "2026-10-10,UPI/333444/swiggy@okaxis/ORDER,550,debit",
        "2026-10-18,UPI/555666/blinkit@okhdfc/GROCERY,920,debit",
        "2026-11-01,NEFT CR SALARY PAYROLL 1002,90000,credit",
        "2026-11-03,UPI/111223/nobroker@okhdfc/RENT,20000,debit",
        "2026-11-05,NETFLIX.COM*8813 MUMBAI,649,debit",
        "2026-11-12,UPI/333445/swiggy@okaxis/ORDER,620,debit",
        "2026-11-20,UPI/555667/blinkit@okhdfc/GROCERY,890,debit",
        "2026-12-01,NEFT CR SALARY PAYROLL 1003,90000,credit",
        "2026-12-03,UPI/111224/nobroker@okhdfc/RENT,20000,debit",
        "2026-12-05,NETFLIX.COM*8814 MUMBAI,649,debit",
    ]
    r = client.post(
        "/api/upload-csv",
        files={"file": ("statement.csv", "\n".join(csv_lines).encode("utf-8"), "text/csv")},
        data={"starting_balance": "40000"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["persona"]["id"] == "custom"
    assert body["privacy_audit"]["total_pii_masked"] > 0
