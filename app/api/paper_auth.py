"""Cookie-based authentication for the local portfolio application."""

import hmac
import os
import re
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.paper_accounts import Accounts, LOGIN_WINDOW_SECONDS, LoginLimited, SESSION_SECONDS
from app.paper_store import default_store_path


class PrivateValidationRoute(APIRoute):
    """Avoid echoing submitted passwords in a request validation response."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def redact(request: Request):
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(422, "Geçerli bir e-posta adresi ve 8–128 karakterli parola girin.") from None

        return redact


router = APIRouter(prefix="/api/auth", tags=["virtual portfolio accounts"], route_class=PrivateValidationRoute)
SESSION_COOKIE = "bist_paper_session"
CSRF_COOKIE = "bist_paper_csrf"
CSRF_HEADER = "X-CSRF-Token"
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        value = value.strip().casefold()
        if not _EMAIL.fullmatch(value):
            raise ValueError("Geçerli bir e-posta adresi girin.")
        return value


def get_accounts() -> Accounts:
    return Accounts(default_store_path())


def _secure_cookie() -> bool:
    return os.getenv("APP_SESSION_SECURE", "false").lower() in {"1", "true", "yes"}


def _cookie(response: Response, name: str, value: str) -> None:
    response.set_cookie(name, value, max_age=SESSION_SECONDS, httponly=True,
                        secure=_secure_cookie(), samesite="lax", path="/api")
    response.headers["Cache-Control"] = "no-store"


def require_csrf(request: Request) -> None:
    cookie = request.cookies.get(CSRF_COOKIE)
    header = request.headers.get(CSRF_HEADER)
    if not cookie or not header or not hmac.compare_digest(cookie.encode(), header.encode()):
        raise HTTPException(403, "Oturum doğrulaması başarısız. Sayfayı yenileyip tekrar deneyin.")


def require_user(request: Request, accounts: Accounts = Depends(get_accounts)) -> dict:
    user = accounts.user_for_session(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise HTTPException(401, "Devam etmek için giriş yapın.")
    return user


@router.get("/csrf")
def csrf(request: Request, response: Response):
    token = request.cookies.get(CSRF_COOKIE) or secrets.token_urlsafe(32)
    _cookie(response, CSRF_COOKIE, token)
    return {"csrf_token": token}


def _sign_in(request: Request, response: Response, accounts: Accounts, user: dict) -> dict:
    accounts.revoke(request.cookies.get(SESSION_COOKIE))
    _cookie(response, SESSION_COOKIE, accounts.session(user["id"]))
    return user


@router.post("/register", status_code=201, dependencies=[Depends(require_csrf)])
def register(credentials: Credentials, request: Request, response: Response,
             accounts: Accounts = Depends(get_accounts)):
    try:
        user = accounts.register(credentials.email, credentials.password)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _sign_in(request, response, accounts, user)


@router.post("/login", dependencies=[Depends(require_csrf)])
def login(credentials: Credentials, request: Request, response: Response,
          accounts: Accounts = Depends(get_accounts)):
    try:
        user = accounts.verify_login(credentials.email, credentials.password,
                                     request.client.host if request.client else "local")
    except LoginLimited as exc:
        raise HTTPException(429, "Çok fazla giriş denemesi. 15 dakika sonra tekrar deneyin.",
                            {"Retry-After": str(LOGIN_WINDOW_SECONDS)}) from exc
    if user is None:
        raise HTTPException(401, "E-posta adresi veya parola yanlış.")
    return _sign_in(request, response, accounts, user)


@router.post("/logout", dependencies=[Depends(require_csrf)])
def logout(request: Request, response: Response, accounts: Accounts = Depends(get_accounts)):
    accounts.revoke(request.cookies.get(SESSION_COOKIE))
    for name in (SESSION_COOKIE, CSRF_COOKIE):
        response.delete_cookie(name, path="/api", secure=_secure_cookie(),
                               httponly=True, samesite="lax")
    response.headers["Cache-Control"] = "no-store"
    return {"signed_out": True}


@router.get("/me")
def me(response: Response, user: dict = Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return user
