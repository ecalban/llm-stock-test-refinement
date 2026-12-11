"""BIST 30 market-model comparison and local virtual portfolio endpoints."""

from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.api.paper_auth import get_accounts, require_csrf, require_user
from app.paper_accounts import Accounts
from app.config import get_settings
from app.bist30 import BIST30_NAMES
from app.developments import recent_developments
from prediction.data import normalize_symbol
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
    return PaperPortfolioService(Path(settings.market_data_dir))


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


@router.post("/stocks/{symbol}/prepare", dependencies=[Depends(require_user), Depends(require_csrf)])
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


@router.get("/stocks/{symbol}/developments")
def stock_developments(symbol: str, days: Literal["7", "14", "30"] = "14"):
    try:
        ticker = normalize_symbol(symbol)
        if ticker[:-3] not in BIST30_NAMES:
            raise ValueError
    except ValueError as exc:
        raise HTTPException(404, "Hisse BIST 30 kataloğunda bulunamadı.") from exc
    return recent_developments(get_settings().market_data_dir / "developments.csv", ticker, days=int(days))


@router.get("/market-events")
def market_events(service: PaperPortfolioService = Depends(get_paper_service)):
    return _call(service.market_events)


def _owned_service(request: Request, response: Response, accounts: Accounts,
                   service: PaperPortfolioService, *, write: bool = False) -> PaperPortfolioService:
    user = require_user(request, accounts)
    if write:
        require_csrf(request)
    response.headers["Cache-Control"] = "no-store"
    return PaperPortfolioService(service.data_dir, service.store.path, owner_id=user["id"])


@router.post("/simulations", status_code=201)
def create_simulation(
    data: SimulationRequest, request: Request, response: Response,
    accounts: Accounts = Depends(get_accounts),
    service: PaperPortfolioService = Depends(get_paper_service),
):
    owned = _owned_service(request, response, accounts, service, write=True)
    return _call(owned.run_simulation, **data.model_dump())


@router.get("/simulations")
def simulations(
    request: Request, response: Response, limit: int = Query(50, ge=1, le=200),
    accounts: Accounts = Depends(get_accounts),
    service: PaperPortfolioService = Depends(get_paper_service),
):
    owned = _owned_service(request, response, accounts, service)
    return {"items": owned.history(limit=limit)}


@router.get("/simulations/{identifier}")
def simulation(
    identifier: str, request: Request, response: Response, refresh_quote: bool = True,
    accounts: Accounts = Depends(get_accounts),
    service: PaperPortfolioService = Depends(get_paper_service),
):
    owned = _owned_service(request, response, accounts, service)
    return _call(owned.simulation, identifier, refresh_quote=refresh_quote)
