"""Página web de chat (RF-05): `GET /` con sus textos configurados y los archivos en `/static`."""

from html import escape
from pathlib import Path
from string import Template
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from rag_assistant.config import Settings, get_settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
STATIC_DIR = WEB_DIR / "static"

router = APIRouter(tags=["web"])


@router.get("/", include_in_schema=False)
def index(settings: Annotated[Settings, Depends(get_settings)]) -> HTMLResponse:
    page = Template((WEB_DIR / "index.html").read_text(encoding="utf-8"))
    return HTMLResponse(
        page.substitute(
            title=escape(settings.web_title),
            description=escape(settings.web_description),
            hint=escape(settings.web_hint),
        )
    )


def mount_static(app: FastAPI) -> None:
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
