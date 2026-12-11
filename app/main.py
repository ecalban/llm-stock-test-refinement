"""FastAPI entry point."""

from pathlib import Path

from fastapi import FastAPI
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from app.api import health, live, paper, paper_auth, prediction, replay, research
from app.config import get_settings


class SPAStaticFiles(StaticFiles):
    """Serve the frontend entry point for client-side routes."""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path == "api" or path.startswith("api/"):
                raise
            if path in {"docs", "docs/oauth2-redirect", "openapi.json", "redoc", "health"}:
                raise
            return await super().get_response("index.html", scope)


def create_app(static_dir: Path | None = None) -> FastAPI:
    """Build the API and optionally mount the compiled single-page frontend."""
    application = FastAPI(title=get_settings().app_name)
    application.include_router(health.router)
    application.include_router(prediction.router)
    application.include_router(paper_auth.router)
    application.include_router(paper.router)
    application.include_router(research.router)
    application.include_router(live.router)
    application.include_router(replay.router)
    frontend_dir = Path(static_dir) if static_dir is not None else Path("frontend/dist")
    if frontend_dir.is_dir():
        application.mount("/", SPAStaticFiles(directory=frontend_dir, html=True), name="frontend")
    return application


app = create_app()
