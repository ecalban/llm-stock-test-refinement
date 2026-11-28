"""FastAPI entry point."""

from fastapi import FastAPI

from app.api import experiments, health, live, prediction
from app.config import get_settings

app = FastAPI(title=get_settings().app_name)
app.include_router(health.router)
app.include_router(prediction.router)
app.include_router(live.router)
app.include_router(experiments.router)
