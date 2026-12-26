"""Página web de chat (RF-05, design.md): se sirve completa y sin dependencias externas."""

import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_assistant.api.web import STATIC_DIR, WEB_DIR
from rag_assistant.config import get_settings
from rag_assistant.main import create_app

WEB_TEXTS = ("RAG_WEB_TITLE", "RAG_WEB_DESCRIPTION", "RAG_WEB_HINT")


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_root_serves_the_chat_page(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert 'id="ask-form"' in html and 'id="question"' in html
    assert 'maxlength="1000"' in html
    assert 'aria-live="polite"' in html
    assert '<label for="question"' in html


@pytest.fixture
def environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[pytest.MonkeyPatch]:
    """Sin los textos del entorno ni del `.env` de quien corre las pruebas."""
    monkeypatch.chdir(tmp_path_factory.mktemp("sin-env"))
    for name in WEB_TEXTS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_page_presents_the_kubernetes_corpus_by_default(environment: pytest.MonkeyPatch) -> None:
    html = TestClient(create_app()).get("/").text

    assert "<title>Asistente de documentación</title>" in html
    assert "<h1>Asistente de documentación</h1>" in html
    assert "Responde solo con la documentación de Kubernetes en español y cita cada fuente." in html
    assert "Prueba con «¿Qué es un Pod?»" in html
    assert "$" not in html


def test_page_texts_come_from_the_configuration(environment: pytest.MonkeyPatch) -> None:
    environment.setenv("RAG_WEB_TITLE", "Asistente de la ferretería")
    environment.setenv("RAG_WEB_DESCRIPTION", "Responde con los documentos de la tienda.")
    environment.setenv("RAG_WEB_HINT", "Prueba con «¿A qué hora abren?».")

    html = TestClient(create_app()).get("/").text

    assert "<title>Asistente de la ferretería</title>" in html
    assert "<h1>Asistente de la ferretería</h1>" in html
    assert "Responde con los documentos de la tienda." in html
    assert "Prueba con «¿A qué hora abren?»." in html
    assert "Kubernetes" not in html and "Pod" not in html


@pytest.mark.parametrize("name", WEB_TEXTS)
def test_configured_texts_are_never_interpreted_as_html(
    environment: pytest.MonkeyPatch, name: str
) -> None:
    environment.setenv(name, "<script>alert('$title')</script> & más")

    html = TestClient(create_app()).get("/").text

    assert "<script>alert" not in html
    assert "&lt;script&gt;alert(&#x27;$title&#x27;)&lt;/script&gt; &amp; más" in html


@pytest.mark.parametrize("name", WEB_TEXTS)
@pytest.mark.parametrize("value", ["", "   "])
def test_app_does_not_start_with_an_empty_text(
    environment: pytest.MonkeyPatch, name: str, value: str
) -> None:
    environment.setenv(name, value)

    with pytest.raises(ValidationError, match=name.removeprefix("RAG_").lower()):
        create_app()


@pytest.mark.parametrize(
    ("path", "content_type"),
    [("/static/app.js", "javascript"), ("/static/styles.css", "text/css")],
)
def test_static_assets_are_served(client: TestClient, path: str, content_type: str) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert content_type in response.headers["content-type"]


def test_page_template_is_not_served_as_a_static_file(client: TestClient) -> None:
    assert client.get("/static/index.html").status_code == 404


def test_page_only_loads_resources_from_the_same_server() -> None:
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    references = re.findall(r'(?:src|href)="([^"]+)"', html)
    assert references
    assert all(ref.startswith("/static/") for ref in references)


def test_script_never_inserts_api_text_as_html() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("//"))

    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert unsafe not in code


def test_page_is_not_part_of_the_api_schema(client: TestClient) -> None:
    assert "/" not in client.get("/openapi.json").json()["paths"]
