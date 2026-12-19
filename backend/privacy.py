"""On-device PII Scrubber & Privacy Shield (USP 2).

Sanitizes bank narrations, UPI handles, account/card numbers, phone numbers,
and emails locally before any ML/DL feature extraction occurs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PrivacyAuditResult:
    """Result of local PII scrubbing for a single text or batch."""
    sanitized_text: str
    redactions: Dict[str, int] = field(default_factory=dict)

    @property
    def total_redacted(self) -> int:
        return sum(self.redactions.values())


# Compiled regex patterns ordered from most specific to general
_PII_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
    ("upi_handle", re.compile(r"\b[a-zA-Z0-9.\-_]{2,}@[a-zA-Z]{2,}\b"), "[UPI_ID]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("card_number", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[CARD]"),
    ("masked_acct", re.compile(r"\b(?:XX+|x+|\*+)\d{3,6}\b"), "[ACCT]"),
    ("utr_ref", re.compile(r"\b(?:UTR|REF|TXN|IMPS|NEFT|UPI)[/: -]*\d{6,16}\b", re.IGNORECASE), "[REF_ID]"),
    ("long_digits", re.compile(r"\b\d{7,16}\b"), "[NUM_ID]"),
    ("phone", re.compile(r"(?:\+91[- ]?|0)?\b[6-9]\d{9}\b"), "[PHONE]"),
]


def scrub_pii(text: str) -> PrivacyAuditResult:
    """Scrubs sensitive financial PII locally while preserving merchant signal."""
    if not text:
        return PrivacyAuditResult(sanitized_text="", redactions={})

    cleaned = str(text).strip()
    counts: Dict[str, int] = {}

    for label, pattern, token in _PII_PATTERNS:
        cleaned, n = pattern.subn(token, cleaned)
        if n > 0:
            counts[label] = counts.get(label, 0) + n

    # Collapse repeated whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return PrivacyAuditResult(sanitized_text=cleaned, redactions=counts)


def pseudonymize_account(raw_account: str) -> str:
    """Deterministically hashes an account identifier for local correlation."""
    digest = hashlib.sha256(raw_account.encode("utf-8")).hexdigest()[:10]
    return f"ACCT-{digest.upper()}"


def scrub_transactions_batch(descriptions: List[str]) -> Tuple[List[str], Dict[str, int], List[Dict[str, str]]]:
    """Scrubs a batch of transaction descriptions and returns aggregate audit stats + sample diffs."""
    sanitized: List[str] = []
    totals: Dict[str, int] = {}
    samples: List[Dict[str, str]] = []

    for raw in descriptions:
        res = scrub_pii(raw)
        sanitized.append(res.sanitized_text)
        for k, v in res.redactions.items():
            totals[k] = totals.get(k, 0) + v
        if res.total_redacted > 0 and len(samples) < 6:
            samples.append({
                "raw_preview": raw[:72] + ("..." if len(raw) > 72 else ""),
                "sanitized": res.sanitized_text[:72] + ("..." if len(res.sanitized_text) > 72 else ""),
                "tokens_masked": ", ".join(f"{k}({v})" for k, v in res.redactions.items()),
            })

    return sanitized, totals, samples
