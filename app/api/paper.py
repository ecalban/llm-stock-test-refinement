"""BIST 30 market-model comparison and local virtual portfolio endpoints."""

import os
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import get_settings
from app.market_data import MarketDataUnavailable
from app.market_models import MODEL_CATALOG
from app.paper_service import PaperPortfolioService

router = APIRouter(prefix="/api/paper", tags=["virtual portfolio"])


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    symbol: str
    model: Literal["logistic_signal", "random_forest", "hist_gradient_boosting"]
    start: date
    end: date
    initial_cash: float = Field(gt=0, le=100_000_000)
    with_market_factors: bool = True
    train_size: int = Field(default=252, ge=252, le=100_000)
    test_size: int = Field(default=21, ge=1, le=10_000)
    commission_bps: float = Field(default=10, ge=0, lt=10_000)
    slippage_bps: float = Field(default=5, ge=0, lt=10_000)

    @model_validator(mode="after")
    def valid_period_and_costs(self):
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        if self.commission_bps + self.slippage_bps >= 10_000:
            raise ValueError("total costs must be less than 10000 bps")
        return self


def get_paper_service() -> PaperPortfolioService:
    settings = get_settings()
    path = Path(os.environ.get("APP_DB_PATH", "data/app.db"))
    return PaperPortfolioService(Path(settings.market_data_dir), path)


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except MarketDataUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/models")
def models():
    return {"items": list(MODEL_CATALOG)}


@router.get("/stocks")
def stocks(service: PaperPortfolioService = Depends(get_paper_service)):
    return service.stocks()


@router.post("/stocks/{symbol}/prepare")
def prepare_stock(symbol: str, service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.prepare_stock, symbol)


@router.get("/stocks/{symbol}/quote")
def stock_quote(symbol: str, service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.quote, symbol)


@router.get("/stocks/{symbol}/signal")
def stock_signal(
    symbol: str,
    model: Literal["logistic_signal", "random_forest", "hist_gradient_boosting"] = "logistic_signal",
    with_market_factors: bool = True,
    service: PaperPortfolioService = Depends(get_paper_service),
):
    return _call(service.latest_signal, symbol, model, with_market_factors)


@router.get("/market-events")
def market_events(service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.market_events)


@router.post("/simulations", status_code=201)
def create_simulation(request: SimulationRequest,
                      service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.run_simulation, **request.model_dump())


@router.get("/simulations")
def simulations(limit: int = Query(50, ge=1, le=200),
                service: PaperPortfolioService = Depends(get_paper_service)):
    return {"items": service.history(limit=limit)}


@router.get("/simulations/{identifier}")
def simulation(identifier: str, refresh_quote: bool = True,
               service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.simulation, identifier, refresh_quote=refresh_quote)
