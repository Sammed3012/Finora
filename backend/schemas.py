"""Pydantic request and response schemas for FinPulse AI API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    date: str
    description: str
    amount: float
    type: str = Field(..., description="credit or debit")
    merchant: Optional[str] = None
    balance: Optional[float] = None


class WhatIfRequest(BaseModel):
    persona_id: str = "aarav"
    horizon_days: int = Field(default=60, ge=14, le=180)
    cancel_merchants: List[str] = Field(default_factory=list)
    category_adjustments: Dict[str, float] = Field(
        default_factory=dict,
        description="Percentage change per category, e.g. {'Dining & Food': -30} means 30% cut",
    )
    income_change_pct: float = Field(default=0.0, ge=-80.0, le=200.0)
    one_time_expense_amount: float = Field(default=0.0, ge=0.0)
    one_time_expense_day: int = Field(default=15, ge=1, le=180)
    new_monthly_emi: float = Field(default=0.0, ge=0.0)
    safety_threshold: float = Field(default=10000.0, ge=0.0)


class AffordabilityRequest(BaseModel):
    persona_id: str = "aarav"
    item_name: str = "Purchase"
    amount: float = Field(..., gt=0)
    is_monthly_emi: bool = False
    target_day: int = Field(default=10, ge=1, le=90)
    safety_threshold: float = Field(default=10000.0, ge=0.0)


class NLQueryRequest(BaseModel):
    persona_id: str = "aarav"
    query: str = Field(..., min_length=2, max_length=400)


class CategorizeRequest(BaseModel):
    descriptions: List[str]
    amounts: Optional[List[float]] = None
    types: Optional[List[str]] = None
