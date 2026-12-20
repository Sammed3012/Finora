"""Curated Financial Benchmark Dataset & Multi-Persona Generator.

Generates:
1. `data/training_benchmark.csv` (~3,600 labeled realistic transactions across 10 categories)
   modeled on open FinTech/PaySim/personal-finance bank statement schemas with realistic
   UPI/NEFT/IMPS/POS narration noise and PII tokens.
2. Four 18-month test personas (`aarav`, `priya`, `rohan`, `meera`) demonstrating distinct
   cash-flow regimes: steady salaried + subscription creep, volatile freelancer, debt-stressed
   EMI burden, and balanced high-saver.
"""

from __future__ import annotations

import os
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

CATEGORIES = [
    "Salary & Income",
    "Housing & Rent",
    "Debt & EMI",
    "Subscriptions",
    "Groceries",
    "Dining & Food",
    "Transport & Fuel",
    "Utilities & Bills",
    "Shopping & Lifestyle",
    "Healthcare & Insurance",
    "Investments & Savings",
]

# Merchant templates per category: (canonical_name, narration_variants, amount_range, txn_type)
_MERCHANT_CATALOG: Dict[str, List[Tuple[str, List[str], Tuple[float, float], str]]] = {
    "Salary & Income": [
        ("ACME TECH PAYROLL", ["NEFT CR ACME TECH PAYROLL {ref}", "SALARY CREDIT ACME TECH {month}", "IMPS/ACME/SAL/{ref}"], (55000, 145000), "credit"),
        ("FREELANCE CLIENT", ["NEFT INWARD CLIENT DESIGN {ref}", "UPI/{ref}/clientpay@okicici/INVOICE", "WIRE CR UPWORK ESCROW {ref}"], (12000, 68000), "credit"),
        ("DIVIDEND & INTEREST", ["ACH CR QUARTERLY DIVIDEND {ref}", "SB INT CREDIT HDFC {acct}", "CASHBACK REWARD CREDIT"], (350, 4500), "credit"),
    ],
    "Housing & Rent": [
        ("NOBROKER RENT", ["UPI/{ref}/nobroker.rent@okhdfc/RENT", "IMPS RENT LANDLORD {ref}", "NEFT HOUSE RENT {month}"], (14000, 32000), "debit"),
        ("SOCIETY MAINT", ["UPI/{ref}/apnamaint@ybl/MAINTENANCE", "POS SOCIETY CLUB MAINT {ref}"], (2200, 5500), "debit"),
    ],
    "Debt & EMI": [
        ("HDFC LOAN EMI", ["ACH DR HDFC AUTO LOAN EMI {ref}", "ECS EMI HDFC PERSONAL LOAN {acct}", "SI EMI BAJAJ FINSERV {ref}"], (4500, 18500), "debit"),
        ("CREDIT CARD BILL", ["BILLDESK HDFC CC PAY {acct}", "UPI/{ref}/cred.club@axis/CCBILL", "IMPS ICICI CARD PAYMENT {ref}"], (5000, 26000), "debit"),
        ("BNPL SIMPL", ["UPI/{ref}/simpl.pay@icici/BNPL", "AUTO DEBIT LAZYPAY DUES {ref}"], (1200, 4800), "debit"),
    ],
    "Subscriptions": [
        ("NETFLIX", ["NETFLIX.COM*{rand4} MUMBAI", "SI/NETFLIX INDIA/{ref}", "UPI/{ref}/netflix@okicici/SUB"], (499, 799), "debit"),
        ("SPOTIFY", ["SPOTIFY INDIA*{rand4}", "UPI/{ref}/spotify@ybl/PREMIUM", "GOOGLE*SPOTIFY {ref}"], (119, 229), "debit"),
        ("ICLOUD STORAGE", ["APPLE.COM/BILL ICLOUD {rand4}", "APPLE SERVICES*ICLOUD {ref}"], (75, 749), "debit"),
        ("CHATGPT PLUS", ["OPENAI *CHATGPT SUB {rand4}", "POS OPENAI SANFRAN {ref}"], (1650, 1950), "debit"),
        ("AMAZON PRIME", ["AMAZON PRIME MEMBERSHIP {ref}", "SI PRIME VIDEO INDIA {rand4}"], (299, 1499), "debit"),
    ],
    "Groceries": [
        ("BLINKIT", ["UPI/{ref}/blinkit@okhdfc/GROCERY", "BLINKIT INSTANT DEL {rand4}", "POS GROFERS BLINKIT"], (240, 1850), "debit"),
        ("ZEPTO", ["UPI/{ref}/zepto.pay@ybl/MART", "ZEPTO NOW MUMBAI {rand4}"], (220, 1600), "debit"),
        ("DMART", ["POS AVENUE SUPERMARTS DMART {acct}", "DMART READY RETAIL {ref}"], (900, 5400), "debit"),
        ("BIGBASKET", ["BIGBASKET TATA DIGITAL {ref}", "UPI/{ref}/bigbasket@icici/VEG"], (450, 3200), "debit"),
    ],
    "Dining & Food": [
        ("SWIGGY", ["UPI/{ref}/swiggy@okaxis/ORDER", "SWIGGY*FOOD ORDER {rand4}", "BUNDL TECH SWIGGY {ref}"], (190, 1150), "debit"),
        ("ZOMATO", ["UPI/{ref}/zomato@hdfcbank/DINING", "ZOMATO MEDIA PVT LTD {rand4}", "ZOMATO GOLD PAY {ref}"], (210, 1450), "debit"),
        ("STARBUCKS", ["POS TATA STARBUCKS {rand4}", "UPI/{ref}/starbucks@ybl/COFFEE"], (320, 890), "debit"),
        ("LOCAL CAFE", ["UPI/{ref}/aroma.cafe@okicici/TEA", "POS BISTRO KITCHEN {rand4}"], (150, 1800), "debit"),
    ],
    "Transport & Fuel": [
        ("UBER", ["UBER INDIA SYSTEMS {rand4}", "UPI/{ref}/uber@okaxis/RIDE", "UBER TRIP HELP {ref}"], (140, 780), "debit"),
        ("OLA CABS", ["OLA ELECTRIC/CABS {ref}", "UPI/{ref}/olacabs@ybl/AUTO"], (110, 620), "debit"),
        ("INDIAN OIL FUEL", ["POS IOCL PETROL PUMP {acct}", "UPI/{ref}/indianoil@sbi/FUEL", "HPCL FUEL STATION {rand4}"], (650, 3400), "debit"),
        ("INDIGO AIRLINES", ["INTERGLOBE AVIATION INDIGO {ref}", "MMT FLIGHT BOOKING {rand4}"], (3200, 11500), "debit"),
    ],
    "Utilities & Bills": [
        ("BESCOM ELECTRICITY", ["BBPS ELECTRICITY BILL {ref}", "UPI/{ref}/bescom.bill@sbi/POWER", "TATA POWER UTILITY {acct}"], (950, 4200), "debit"),
        ("AIRTEL FIBER", ["AIRTEL BROADBAND BILL {ref}", "UPI/{ref}/airtel@okhdfc/WIFI", "JIO FIBER RECHARGE {rand4}"], (599, 1499), "debit"),
        ("INDANE GAS", ["BBPS LPG GAS CYLINDER {ref}", "UPI/{ref}/indane@ybl/GAS"], (850, 1150), "debit"),
    ],
    "Shopping & Lifestyle": [
        ("AMAZON RETAIL", ["AMAZON PAY INDIA {ref}", "AMZN MKTP IN*{rand4}", "POS AMAZON SHOPPING"], (450, 8900), "debit"),
        ("MYNTRA", ["MYNTRA DESIGNS PVT {ref}", "UPI/{ref}/myntra@icici/APPAREL"], (650, 4800), "debit"),
        ("DECATHLON", ["POS DECATHLON SPORTS {rand4}", "UPI/{ref}/decathlon@okaxis/GEAR"], (799, 5500), "debit"),
        ("CROMA ELECTRONICS", ["POS INFINITI CROMA {acct}", "CROMA RETAIL STORE {ref}"], (1500, 24000), "debit"),
    ],
    "Healthcare & Insurance": [
        ("APOLLO PHARMACY", ["POS APOLLO PHARMACY {rand4}", "UPI/{ref}/apollo.med@okhdfc/MEDS"], (220, 2600), "debit"),
        ("1MG LABS", ["TATA 1MG HEALTHCARE {ref}", "PRACTO CONSULTATION {rand4}"], (450, 3200), "debit"),
        ("HDFC ERGO HEALTH", ["SI HDFC ERGO HEALTH INS {acct}", "LIC PREMIUM ACH DR {ref}"], (1800, 6500), "debit"),
    ],
    "Investments & Savings": [
        ("ZERODHA COIN SIP", ["ACH DR BSE STAR MF ZERODHA {ref}", "UPI/{ref}/zerodha.brok@hdfc/SIP"], (2500, 20000), "debit"),
        ("GROWW MUTUAL FUND", ["ICCL GROWW SIP AUTO {ref}", "UPI/{ref}/groww.mf@okicici/MF"], (2000, 15000), "debit"),
        ("PPF DEPOSIT", ["IMPS PPF DEPOSIT {acct}", "SBI PPF CONTRIBUTION {ref}"], (3000, 12500), "debit"),
    ],
}


def _format_narration(template: str, rng: random.Random, tx_date: date) -> str:
    ref = f"{rng.randint(10000000, 99999999)}"
    rand4 = f"{rng.randint(1000, 9999)}"
    acct = f"XX{rng.randint(1024, 9876)}"
    month = tx_date.strftime("%b%y").upper()
    return template.format(ref=ref, rand4=rand4, acct=acct, month=month)


def generate_training_benchmark(output_path: Path, n_samples: int = 3850, seed: int = 42) -> pd.DataFrame:
    """Generates a balanced, noisy multi-category labeled dataset for ML training & evaluation."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    rows = []
    start_date = date(2025, 1, 1)
    per_cat = n_samples // len(CATEGORIES)

    for category in CATEGORIES:
        merchants = _MERCHANT_CATALOG[category]
        for i in range(per_cat):
            merchant, templates, (lo, hi), tx_type = merchants[i % len(merchants)]
            tx_date = start_date + timedelta(days=rng.randint(0, 650))
            tmpl = rng.choice(templates)
            desc = _format_narration(tmpl, rng, tx_date)

            # Realistic right-skewed amount distribution inside category range
            raw_amt = np_rng.uniform(lo, hi)
            if category in ("Subscriptions", "Utilities & Bills", "Debt & EMI", "Housing & Rent"):
                # Cleaner round numbers for commitments
                amount = float(round(raw_amt / 10) * 10) if raw_amt > 1000 else float(round(raw_amt))
            else:
                amount = float(round(raw_amt, 2))

            # Inject realistic noisy / ambiguous bank narrations (~7%) where amount & type disambiguate
            r_noise = rng.random()
            if r_noise < 0.04:
                desc = f"UPI/{rng.randint(10000000,99999999)}/merchant{rng.randint(10,99)}@okaxis/PAY"
            elif r_noise < 0.07:
                desc = f"AMAZON PAY INDIA {rng.randint(100000,999999)}" if category in ("Groceries", "Utilities & Bills", "Shopping & Lifestyle") else f"POS TERMINAL {rng.randint(1000,9999)} MUMBAI"
            elif r_noise < 0.14:
                desc = f"{desc} #{rng.randint(10, 99)}"

            rows.append({
                "date": tx_date.isoformat(),
                "description": desc,
                "merchant": merchant,
                "amount": amount,
                "type": tx_type,
                "category": category,
            })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


PERSONA_METADATA: Dict[str, Dict[str, object]] = {
    "aarav": {
        "id": "aarav",
        "name": "Aarav Mehta",
        "role": "Salaried Product Engineer (Bengaluru)",
        "summary": "Steady ₹1.12L salary, ₹24k rent, ₹15k SIP, plus rising dining spend & 2 creeping subscriptions.",
        "starting_balance": 68000.0,
        "monthly_income": 112000.0,
    },
    "priya": {
        "id": "priya",
        "name": "Priya Nair",
        "role": "Independent UX Freelancer (Mumbai)",
        "summary": "Lumpy irregular client payouts, steady rent/cloud subscriptions, high mid-quarter liquidity volatility.",
        "starting_balance": 54000.0,
        "monthly_income": 88000.0,
    },
    "rohan": {
        "id": "rohan",
        "name": "Rohan Kulkarni",
        "role": "Early-Career Analyst with High EMI Load (Pune)",
        "summary": "₹58k salary heavily loaded with auto EMI, BNPL, credit card dues; faces Day 12–18 liquidity crunch.",
        "starting_balance": 21500.0,
        "monthly_income": 58000.0,
    },
    "meera": {
        "id": "meera",
        "name": "Meera Iyer",
        "role": "Disciplined Saver & Index Investor (Chennai)",
        "summary": "₹1.30L salary, controlled lifestyle, ₹35k/mo automated SIPs, >6 months emergency runway.",
        "starting_balance": 195000.0,
        "monthly_income": 130000.0,
    },
}


def _generate_persona_df(persona_id: str, end_date: date = date(2026, 12, 17), months: int = 18, seed: int = 100) -> pd.DataFrame:
    """Builds 18 months of coherent daily transactions with realistic recurring schedules & anomalies."""
    rng = random.Random(seed + hash(persona_id) % 1000)
    np_rng = np.random.default_rng(seed + abs(hash(persona_id)) % 1000)

    start_date = end_date - timedelta(days=months * 30)
    txs: List[Dict[str, object]] = []

    def add_tx(d: date, desc: str, merchant: str, amt: float, ttype: str, cat: str) -> None:
        if start_date <= d <= end_date:
            txs.append({
                "date": d.isoformat(),
                "description": desc,
                "merchant": merchant,
                "amount": round(float(amt), 2),
                "type": ttype,
                "category": cat,
            })

    # Walk month by month
    cur = date(start_date.year, start_date.month, 1)
    month_idx = 0
    while cur <= end_date:
        y, m = cur.year, cur.month
        m_label = cur.strftime("%b%y").upper()

        def clamped_day(day: int) -> date:
            # Safe day inside month
            next_m = date(y + (m // 12), (m % 12) + 1, 1)
            last_d = (next_m - timedelta(days=1)).day
            return date(y, m, min(day, last_d))

        if persona_id == "aarav":
            # Salary on 1st
            add_tx(clamped_day(1), f"NEFT CR ACME TECH PAYROLL {rng.randint(100000,999999)} {m_label}", "ACME TECH PAYROLL", 112000.0, "credit", "Salary & Income")
            # Rent on 3rd
            add_tx(clamped_day(3), f"UPI/{rng.randint(1000000,9999999)}/nobroker.rent@okhdfc/RENT", "NOBROKER RENT", 24500.0, "debit", "Housing & Rent")
            # SIP on 5th
            add_tx(clamped_day(5), f"ACH DR BSE STAR MF ZERODHA {rng.randint(100000,999999)}", "ZERODHA COIN SIP", 15000.0, "debit", "Investments & Savings")
            # Auto EMI on 10th
            add_tx(clamped_day(10), f"ACH DR HDFC AUTO LOAN EMI XX4821", "HDFC LOAN EMI", 11400.0, "debit", "Debt & EMI")
            # Subscriptions with deliberate price creep in recent 4 months!
            netflix_amt = 649.0 if month_idx < 14 else 799.0  # +23% hike!
            add_tx(clamped_day(7), f"NETFLIX.COM*{rng.randint(1000,9999)} MUMBAI", "NETFLIX", netflix_amt, "debit", "Subscriptions")
            spotify_amt = 119.0 if month_idx < 15 else 179.0  # +50% hike!
            add_tx(clamped_day(14), f"SPOTIFY INDIA*{rng.randint(1000,9999)}", "SPOTIFY", spotify_amt, "debit", "Subscriptions")
            add_tx(clamped_day(18), f"OPENAI *CHATGPT SUB {rng.randint(1000,9999)}", "CHATGPT PLUS", 1750.0, "debit", "Subscriptions")
            add_tx(clamped_day(21), f"AIRTEL BROADBAND BILL {rng.randint(100000,999999)}", "AIRTEL FIBER", 999.0, "debit", "Utilities & Bills")
            add_tx(clamped_day(12), f"BBPS ELECTRICITY BILL {rng.randint(100000,999999)}", "BESCOM ELECTRICITY", 1850 + rng.randint(-250, 450), "debit", "Utilities & Bills")

            # Dining & Groceries (deliberate recent dining surge in last 2 months)
            dining_mult = 1.42 if month_idx >= 16 else 1.0
            for _ in range(rng.randint(10, 15)):
                d = clamped_day(rng.randint(1, 28))
                amt = np_rng.uniform(280, 950) * dining_mult
                if d.weekday() >= 4:
                    amt *= 1.25
                merch = rng.choice(["SWIGGY", "ZOMATO", "STARBUCKS"])
                add_tx(d, f"UPI/{rng.randint(1000000,9999999)}/{merch.lower()}@okaxis/FOOD", merch, amt, "debit", "Dining & Food")

            for _ in range(rng.randint(5, 8)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"UPI/{rng.randint(1000000,9999999)}/blinkit@okhdfc/GROCERY", "BLINKIT", np_rng.uniform(420, 1650), "debit", "Groceries")

            for _ in range(rng.randint(4, 7)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"UBER INDIA SYSTEMS {rng.randint(1000,9999)}", "UBER", np_rng.uniform(180, 620), "debit", "Transport & Fuel")

            for _ in range(rng.randint(1, 3)):
                d = clamped_day(rng.randint(6, 26))
                add_tx(d, f"AMZN MKTP IN*{rng.randint(1000,9999)}", "AMAZON RETAIL", np_rng.uniform(900, 4500), "debit", "Shopping & Lifestyle")

        elif persona_id == "priya":
            # Lumpy freelance income: some months 1 invoice, some months 2, occasional dry month
            if month_idx % 4 != 2:
                add_tx(clamped_day(rng.randint(9, 16)), f"WIRE CR UPWORK ESCROW {rng.randint(100000,999999)}", "FREELANCE CLIENT", np_rng.uniform(48000, 74000), "credit", "Salary & Income")
            if month_idx % 2 == 0:
                add_tx(clamped_day(rng.randint(21, 27)), f"UPI/{rng.randint(1000000,9999999)}/clientpay@okicici/INVOICE", "FREELANCE CLIENT", np_rng.uniform(28000, 56000), "credit", "Salary & Income")
            # Commitments hit early month regardless of invoice arrival!
            add_tx(clamped_day(2), f"IMPS RENT LANDLORD {rng.randint(100000,999999)}", "NOBROKER RENT", 26000.0, "debit", "Housing & Rent")
            add_tx(clamped_day(6), f"OPENAI *CHATGPT SUB {rng.randint(1000,9999)}", "CHATGPT PLUS", 1800.0, "debit", "Subscriptions")
            add_tx(clamped_day(8), f"APPLE.COM/BILL ICLOUD {rng.randint(1000,9999)}", "ICLOUD STORAGE", 749.0, "debit", "Subscriptions")
            add_tx(clamped_day(11), f"NETFLIX.COM*{rng.randint(1000,9999)} MUMBAI", "NETFLIX", 649.0, "debit", "Subscriptions")
            add_tx(clamped_day(15), f"AIRTEL BROADBAND BILL {rng.randint(100000,999999)}", "AIRTEL FIBER", 1299.0, "debit", "Utilities & Bills")
            add_tx(clamped_day(17), f"SI HDFC ERGO HEALTH INS XX9012", "HDFC ERGO HEALTH", 2850.0, "debit", "Healthcare & Insurance")

            for _ in range(rng.randint(7, 11)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"UPI/{rng.randint(1000000,9999999)}/zomato@hdfcbank/DINING", "ZOMATO", np_rng.uniform(250, 1100), "debit", "Dining & Food")
            for _ in range(rng.randint(5, 7)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"ZEPTO NOW MUMBAI {rng.randint(1000,9999)}", "ZEPTO", np_rng.uniform(350, 1400), "debit", "Groceries")
            for _ in range(rng.randint(4, 6)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"UBER TRIP HELP {rng.randint(1000,9999)}", "UBER", np_rng.uniform(200, 750), "debit", "Transport & Fuel")

        elif persona_id == "rohan":
            # Salary on 2nd
            add_tx(clamped_day(2), f"SALARY CREDIT ACME TECH {m_label}", "ACME TECH PAYROLL", 58000.0, "credit", "Salary & Income")
            # Heavy commitment cluster between Day 4 and Day 14 -> causes real stress!
            add_tx(clamped_day(4), f"NEFT HOUSE RENT {m_label}", "NOBROKER RENT", 15500.0, "debit", "Housing & Rent")
            add_tx(clamped_day(6), f"ACH DR HDFC AUTO LOAN EMI {rng.randint(100000,999999)}", "HDFC LOAN EMI", 12800.0, "debit", "Debt & EMI")
            add_tx(clamped_day(9), f"BILLDESK HDFC CC PAY XX7741", "CREDIT CARD BILL", 9500 + rng.randint(0, 3500), "debit", "Debt & EMI")
            add_tx(clamped_day(11), f"UPI/{rng.randint(1000000,9999999)}/simpl.pay@icici/BNPL", "BNPL SIMPL", 3600.0, "debit", "Debt & EMI")
            add_tx(clamped_day(12), f"NETFLIX.COM*{rng.randint(1000,9999)} MUMBAI", "NETFLIX", 649.0, "debit", "Subscriptions")
            add_tx(clamped_day(13), f"SPOTIFY INDIA*{rng.randint(1000,9999)}", "SPOTIFY", 199.0, "debit", "Subscriptions")
            add_tx(clamped_day(14), f"AMAZON PRIME MEMBERSHIP {rng.randint(100000,999999)}", "AMAZON PRIME", 299.0, "debit", "Subscriptions")
            add_tx(clamped_day(16), f"JIO FIBER RECHARGE {rng.randint(1000,9999)}", "AIRTEL FIBER", 799.0, "debit", "Utilities & Bills")

            for _ in range(rng.randint(8, 12)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"SWIGGY*FOOD ORDER {rng.randint(1000,9999)}", "SWIGGY", np_rng.uniform(210, 680), "debit", "Dining & Food")
            for _ in range(rng.randint(3, 5)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"POS AVENUE SUPERMARTS DMART XX3312", "DMART", np_rng.uniform(850, 2100), "debit", "Groceries")
            for _ in range(rng.randint(3, 5)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"POS IOCL PETROL PUMP XX1109", "INDIAN OIL FUEL", np_rng.uniform(550, 1400), "debit", "Transport & Fuel")

        elif persona_id == "meera":
            add_tx(clamped_day(1), f"NEFT CR ACME TECH PAYROLL {rng.randint(100000,999999)} {m_label}", "ACME TECH PAYROLL", 130000.0, "credit", "Salary & Income")
            if month_idx % 3 == 0:
                add_tx(clamped_day(18), f"ACH CR QUARTERLY DIVIDEND {rng.randint(100000,999999)}", "DIVIDEND & INTEREST", 3400.0, "credit", "Salary & Income")
            add_tx(clamped_day(3), f"UPI/{rng.randint(1000000,9999999)}/nobroker.rent@okhdfc/RENT", "NOBROKER RENT", 22000.0, "debit", "Housing & Rent")
            add_tx(clamped_day(5), f"ICCL GROWW SIP AUTO {rng.randint(100000,999999)}", "GROWW MUTUAL FUND", 25000.0, "debit", "Investments & Savings")
            add_tx(clamped_day(6), f"IMPS PPF DEPOSIT XX5520", "PPF DEPOSIT", 10000.0, "debit", "Investments & Savings")
            add_tx(clamped_day(10), f"SI HDFC ERGO HEALTH INS XX5520", "HDFC ERGO HEALTH", 2400.0, "debit", "Healthcare & Insurance")
            add_tx(clamped_day(12), f"BBPS ELECTRICITY BILL {rng.randint(100000,999999)}", "BESCOM ELECTRICITY", 1650.0, "debit", "Utilities & Bills")
            add_tx(clamped_day(14), f"AIRTEL BROADBAND BILL {rng.randint(100000,999999)}", "AIRTEL FIBER", 999.0, "debit", "Utilities & Bills")
            add_tx(clamped_day(19), f"SPOTIFY INDIA*{rng.randint(1000,9999)}", "SPOTIFY", 119.0, "debit", "Subscriptions")

            for _ in range(rng.randint(4, 6)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"BIGBASKET TATA DIGITAL {rng.randint(100000,999999)}", "BIGBASKET", np_rng.uniform(700, 2300), "debit", "Groceries")
            for _ in range(rng.randint(3, 5)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"UPI/{rng.randint(1000000,9999999)}/aroma.cafe@okicici/TEA", "LOCAL CAFE", np_rng.uniform(220, 750), "debit", "Dining & Food")
            for _ in range(rng.randint(2, 4)):
                d = clamped_day(rng.randint(1, 28))
                add_tx(d, f"HPCL FUEL STATION {rng.randint(1000,9999)}", "INDIAN OIL FUEL", np_rng.uniform(800, 1900), "debit", "Transport & Fuel")

        # Advance to next month
        month_idx += 1
        cur = date(y + (m // 12), (m % 12) + 1, 1)

    df = pd.DataFrame(txs).sort_values("date").reset_index(drop=True)

    # Compute running balance deterministically from persona's target ending/starting liquidity
    start_bal = float(PERSONA_METADATA[persona_id]["starting_balance"])
    bal = start_bal
    balances = []
    for _, row in df.iterrows():
        delta = float(row["amount"]) if row["type"] == "credit" else -float(row["amount"])
        bal = round(bal + delta, 2)
        balances.append(bal)
    df["balance"] = balances
    return df


def ensure_all_datasets(base_dir: Path) -> Dict[str, Path]:
    """Ensures benchmark training CSV and all 4 persona CSVs exist on disk."""
    data_dir = base_dir / "data"
    personas_dir = data_dir / "personas"
    if not personas_dir.exists():
        personas_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    bench_path = data_dir / "training_benchmark.csv"
    if not bench_path.exists():
        generate_training_benchmark(bench_path)
    paths["benchmark"] = bench_path

    for pid in PERSONA_METADATA:
        p_path = personas_dir / f"{pid}.csv"
        if not p_path.exists():
            df = _generate_persona_df(pid)
            df.to_csv(p_path, index=False)
        paths[pid] = p_path

    return paths
