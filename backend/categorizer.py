"""Automated Transaction Categorizer (ML Engineer Module).

Hybrid NLP + Tabular soft-voting ensemble trained on PII-scrubbed bank narrations:
- Word TF-IDF (1-2 grams) + Character-WB TF-IDF (3-5 grams)
- Engineered tabular signals: log1p(amount), is_credit, roundness, day_of_month
- Model A: Multinomial Logistic Regression (L2, balanced)
- Model B: Random Forest on TruncatedSVD(48) + tabular features
Produces calibrated probabilities + top contributing keywords per prediction.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from backend.privacy import scrub_transactions_batch


def _extract_tabular_features(df: pd.DataFrame) -> np.ndarray:
    amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    log_amt = np.log1p(amounts)
    is_credit = (df["type"].astype(str).str.lower() == "credit").astype(float).to_numpy()
    is_round_100 = ((amounts >= 100) & (np.isclose(amounts % 100, 0) | np.isclose(amounts % 50, 0))).astype(float)

    if "date" in df.columns:
        parsed = pd.to_datetime(df["date"], errors="coerce")
        dom = parsed.dt.day.fillna(15).to_numpy() / 31.0
        is_weekend = (parsed.dt.day_of_week.fillna(2) >= 5).astype(float).to_numpy()
    else:
        dom = np.full(len(df), 0.5)
        is_weekend = np.zeros(len(df))

    return np.column_stack([log_amt, is_credit, is_round_100, dom, is_weekend])


class TransactionCategorizer:
    """Hybrid NLP + Tabular transaction classifier with explainable token attribution."""

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3500,
            min_df=2,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9_]{1,}\b",
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=4500,
            min_df=3,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.svd = TruncatedSVD(n_components=48, random_state=42)
        self.lr = LogisticRegression(C=3.5, max_iter=1000, random_state=42)
        self.rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            random_state=42,
            n_jobs=1 if os.environ.get("VERCEL") else -1,
        )
        self.classes_: List[str] = []
        self.metrics: Dict[str, Any] = {}
        self.is_trained = False

    def _build_features(self, texts: List[str], tab_raw: np.ndarray, fit: bool = False) -> Tuple[csr_matrix, np.ndarray]:
        if fit:
            xw = self.word_vec.fit_transform(texts)
            xc = self.char_vec.fit_transform(texts)
            tab_scaled = self.scaler.fit_transform(tab_raw)
            x_text = hstack([xw, xc]).tocsr()
            x_svd = self.svd.fit_transform(x_text)
        else:
            xw = self.word_vec.transform(texts)
            xc = self.char_vec.transform(texts)
            tab_scaled = self.scaler.transform(tab_raw)
            x_text = hstack([xw, xc]).tocsr()
            x_svd = self.svd.transform(x_text)

        x_lr = hstack([x_text, csr_matrix(tab_scaled)]).tocsr()
        x_rf = np.hstack([x_svd, tab_scaled])
        return x_lr, x_rf

    def train(self, benchmark_csv: Path, artifacts_dir: Path) -> Dict[str, Any]:
        df = pd.read_csv(benchmark_csv)
        sanitized_texts, _, _ = scrub_transactions_batch(df["description"].astype(str).tolist())
        tab_raw = _extract_tabular_features(df)
        y = df["category"].astype(str).to_numpy()

        idx_train, idx_test = train_test_split(
            np.arange(len(df)), test_size=0.20, random_state=42, stratify=y
        )

        texts_train = [sanitized_texts[i] for i in idx_train]
        texts_test = [sanitized_texts[i] for i in idx_test]

        x_lr_tr, x_rf_tr = self._build_features(texts_train, tab_raw[idx_train], fit=True)
        x_lr_te, x_rf_te = self._build_features(texts_test, tab_raw[idx_test], fit=False)

        self.lr.fit(x_lr_tr, y[idx_train])
        self.rf.fit(x_rf_tr, y[idx_train])
        self.classes_ = list(self.lr.classes_)
        self.is_trained = True

        # Soft-vote ensemble: 0.72 Logistic (high-dim n-grams) + 0.28 Random Forest (non-linear amount/type)
        p_te = 0.72 * self.lr.predict_proba(x_lr_te) + 0.28 * self.rf.predict_proba(x_rf_te)
        y_pred = [self.classes_[int(i)] for i in np.argmax(p_te, axis=1)]

        acc = float(accuracy_score(y[idx_test], y_pred))
        macro_f1 = float(f1_score(y[idx_test], y_pred, average="macro"))
        weighted_f1 = float(f1_score(y[idx_test], y_pred, average="weighted"))
        report = classification_report(y[idx_test], y_pred, output_dict=True, zero_division=0)

        per_class = [
            {
                "category": cat,
                "precision": round(float(report[cat]["precision"]), 4),
                "recall": round(float(report[cat]["recall"]), 4),
                "f1": round(float(report[cat]["f1-score"]), 4),
                "support": int(report[cat]["support"]),
            }
            for cat in self.classes_
            if cat in report
        ]

        self.metrics = {
            "model_name": "Hybrid TF-IDF (Word+Char) + Tabular Soft-Vote Ensemble (LR + RF)",
            "dataset_size": int(len(df)),
            "train_size": int(len(idx_train)),
            "test_size": int(len(idx_test)),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "per_class": per_class,
        }

        try:
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            with open(artifacts_dir / "categorizer.pkl", "wb") as f:
                pickle.dump(self, f)
            with open(artifacts_dir / "categorizer_metrics.json", "w", encoding="utf-8") as f:
                json.dump(self.metrics, f, indent=2)
        except OSError:
            tmp_dir = Path(tempfile.gettempdir()) / "finora_artifacts"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with open(tmp_dir / "categorizer.pkl", "wb") as f:
                pickle.dump(self, f)
            with open(tmp_dir / "categorizer_metrics.json", "w", encoding="utf-8") as f:
                json.dump(self.metrics, f, indent=2)

        return self.metrics

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predicts categories, calibrated confidence, and top explanation tokens on a transaction DataFrame."""
        if not self.is_trained:
            raise RuntimeError("Categorizer is not trained.")

        work = df.copy()
        sanitized, audit_totals, audit_samples = scrub_transactions_batch(work["description"].astype(str).tolist())
        work["sanitized_description"] = sanitized
        tab_raw = _extract_tabular_features(work)

        x_lr, x_rf = self._build_features(sanitized, tab_raw, fit=False)
        probs = 0.72 * self.lr.predict_proba(x_lr) + 0.28 * self.rf.predict_proba(x_rf)
        best_idx = np.argmax(probs, axis=1)
        best_conf = probs[np.arange(len(work)), best_idx]
        preds = [self.classes_[int(i)] for i in best_idx]

        # Extract top contributing word tokens from LR coefficients for explainability
        word_names = self.word_vec.get_feature_names_out()
        n_words = len(word_names)
        xw = self.word_vec.transform(sanitized)

        reasons: List[str] = []
        for row_i in range(len(work)):
            cls_idx = int(best_idx[row_i])
            coefs = self.lr.coef_[cls_idx][:n_words]
            row_vec = xw[row_i]
            nz_cols = row_vec.indices
            if len(nz_cols) > 0:
                scores = [(word_names[c], float(row_vec[0, c] * coefs[c])) for c in nz_cols]
                scores.sort(key=lambda t: t[1], reverse=True)
                top_tokens = [tok for tok, sc in scores[:3] if sc > 0]
            else:
                top_tokens = []
            if not top_tokens:
                # Fallback clean tokens
                toks = re.findall(r"[A-Za-z]{3,}", sanitized[row_i])[:3]
                top_tokens = [t.lower() for t in toks]
            reasons.append(", ".join(top_tokens) if top_tokens else "amount+type pattern")

        work["predicted_category"] = preds
        work["confidence"] = np.round(best_conf, 4)
        work["needs_review"] = work["confidence"] < 0.65
        work["explanation_tokens"] = reasons
        work.attrs["privacy_audit"] = {
            "total_transactions": len(work),
            "redactions_by_type": audit_totals,
            "total_pii_masked": sum(audit_totals.values()),
            "sample_diffs": audit_samples,
        }
        return work


def load_or_train_categorizer(benchmark_csv: Path, artifacts_dir: Path) -> TransactionCategorizer:
    tmp_pkl = Path(tempfile.gettempdir()) / "finora_artifacts" / "categorizer.pkl"
    for pkl_path in (artifacts_dir / "categorizer.pkl", tmp_pkl):
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                model: TransactionCategorizer = pickle.load(f)
                if getattr(model, "is_trained", False):
                    return model
    model = TransactionCategorizer()
    model.train(benchmark_csv, artifacts_dir)
    return model
