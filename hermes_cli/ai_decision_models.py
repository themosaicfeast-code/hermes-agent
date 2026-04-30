"""Structured request/response models for Hermes AI trade decisions."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

try:
    from pydantic import BaseModel, Field, ConfigDict
except ImportError:  # pragma: no cover - pydantic v1 fallback
    from pydantic import BaseModel, Field
    ConfigDict = None  # type: ignore[assignment]

TradeDecisionAction = Literal["BUY", "SELL", "WAIT"]
TradeDecisionStance = Literal["BULLISH", "BEARISH", "NEUTRAL"]


class TradeDecisionRequest(BaseModel):
    """Structured input sent by the tradingbot client."""

    request_id: Optional[str] = None
    symbol: str = Field(..., description="Primary market symbol or instrument identifier")
    timeframe: Optional[str] = Field(
        default=None,
        description="Requested analysis timeframe, e.g. 1m / 15m / 1h / 1d",
    )
    market_snapshot: Dict[str, Any] = Field(default_factory=dict)
    portfolio_state: Dict[str, Any] = Field(default_factory=dict)
    risk_profile: Dict[str, Any] = Field(default_factory=dict)
    allowed_actions: List[str] = Field(
        default_factory=lambda: ["BUY", "SELL", "WAIT"],
    )
    notes: Optional[str] = None

    if ConfigDict is not None:
        model_config = ConfigDict(extra="allow")
    else:  # pragma: no cover - pydantic v1 fallback
        class Config:
            extra = "allow"


class TradeDecisionResponse(BaseModel):
    """Structured decision emitted by the AI endpoint."""

    request_id: Optional[str] = None
    decision: TradeDecisionAction
    stance: TradeDecisionStance
    confidence: float = Field(..., ge=0.0, le=1.0)
    summary: str
    rationale: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    model_name: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None

    if ConfigDict is not None:
        model_config = ConfigDict(extra="forbid")
    else:  # pragma: no cover - pydantic v1 fallback
        class Config:
            extra = "forbid"
