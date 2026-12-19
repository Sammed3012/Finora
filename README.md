# FinPulse AI — Privacy-First Personal Financial Health & Cash-Flow Copilot (FT-05)

**FinPulse AI** is an end-to-end, privacy-first personal financial intelligence system built across four engineering disciplines (**Fullstack, ML Engineering, Data Science, and Deep Learning**). It moves beyond static expense categorization to provide transparent multi-quantile cash-flow forecasts, recurring commitment & subscription-creep detection, proactive stress alerts, counterfactual what-if simulations, and auditable natural-language queries — all **100% locally on-device**.

---

## 3 Standout USPs

1. **USP 1 — Cash-Flow Stress-Test & Minimum-Balance Radar (Monte Carlo + DL Quantile Envelope)**
   Monthly averages hide dangerous mid-month liquidity crunches when Rent, EMIs, and BNPL bills debit *before* payday or during freelance dry spells. FinPulse combines deterministic recurring calendars with a **PyTorch GRU Multi-Quantile Sequence Forecaster** (`[P10, P50, P90]`) and **300 Monte Carlo cash-flow paths** to compute daily stress probability, identify exact **Crunch Window dates**, and calculate a **Safe-to-Spend daily allowance**.
2. **USP 2 — Zero-Leakage On-Device Privacy Shield + Explainable Evidence Trail**
   Every bank narration passes through an inspectable local **PII Scrubber** (`backend/privacy.py`) that masks UPI handles, card digits, masked account numbers, UTR references, and phone numbers *before* any ML/DL model sees the text. Every prediction, alert, and NL Copilot response exposes top contributing ML tokens or exact query logic.
3. **USP 3 — "Can I Afford This?" Life-Event & Affordability Copilot**
   Couples counterfactual simulation with natural-language queries to evaluate one-time purchases or new EMIs against the 10th-percentile (P10) worst-case liquidity floor over 90 days, issuing a **GREEN / AMBER / RED** verdict with the optimal purchase date.

---

## Architecture & Datasets

| Layer | Implementation | File |
| :--- | :--- | :--- |
| **Input & Privacy** | Local CSV parser + Regex PII Scrubber + Audit Report | `backend/privacy.py`, `backend/main.py` |
| **Datasets** | 3,850-row curated multi-rail FinTech benchmark (`data/training_benchmark.csv`) + 4 18-month test personas (`aarav`, `priya`, `rohan`, `meera`) + Custom CSV upload | `backend/data_generator.py` |
| **ML Categorizer** | Hybrid Word+Char TF-IDF + Tabular features (`log_amount`, `is_credit`, roundness, day/weekend) soft-voted Logistic Regression + Random Forest ensemble | `backend/categorizer.py` |
| **Recurring & Creep** | Merchant canonicalization + inter-arrival interval clustering + subscription price-hike detector | `backend/recurring.py` |
| **DL Forecaster** | PyTorch GRU Multi-Quantile Pinball Sequence Network + 300-path Monte Carlo Stress Simulator | `backend/forecaster.py` |
| **Health & Copilot** | 5-pillar Financial Health Index (0–100), proactive anomaly alerts, counterfactual What-If simulator, local NL intent/ledger engine | `backend/health_engine.py`, `backend/simulator.py`, `backend/nl_copilot.py` |
| **Frontend UI** | React 18 + Vite + Tailwind CSS + Recharts interactive 5-tab investigation dashboard | `frontend/` |

---

## Key Assumptions & Limitations

### Assumptions
- All PII redaction, ML categorization, DL forecasting, and NL query execution run 100% locally with zero third-party API calls.
- Recurring commitments require at least 3 historical debit occurrences with regular weekly, bi-weekly, monthly, or quarterly cadence.
- Investments & Savings outflows (SIPs, PPF) are treated as wealth accumulation rather than consumption burn when calculating the true savings rate.

### Limitations
- Multi-account transfers (e.g., bank-to-credit-card internal transfers across multiple unlinked statements) are modeled on a single consolidated ledger.
- Black-swan shocks (unexpected job loss or large medical bills) outside historical variance must be stress-tested via the What-If Simulator rather than predicted autonomously.
- Built-in persona ledgers are synthetically generated benchmarks calibrated to Indian FinTech payment rails (UPI, NEFT, IMPS, ACH/ECS) for reproducible demonstration alongside custom CSV uploads.

---

## Running Locally

```powershell
# 1. Backend + ML/DL API (from project root)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000

# 2. Frontend UI (in frontend/)
cd frontend
npm run dev

# 3. Run automated verification suite
.\.venv\Scripts\python.exe -m pytest -v
```
