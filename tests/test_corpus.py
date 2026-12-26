"""Los corpus versionados se cargan completos y sin restos de Hugo ni HTML (data/SOURCES.md)."""

from functools import cache
from pathlib import Path

import pytest

from rag_assistant.adapters.loaders.markdown import MarkdownLoader
from rag_assistant.domain.chunking import DEFAULT_MAX_CHARS, split_document
from rag_assistant.domain.document import Document
from rag_assistant.domain.errors import EmptyDocumentError

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus" / "kubernetes" / "concepts"
FILES = sorted(CORPUS.rglob("*.md"))
DEMO_FILES = sorted((CORPUS.parents[1] / "ferreteria").rglob("*"))


@cache
def load_corpus() -> tuple[list[Document], list[Path]]:
    loader = MarkdownLoader()
    loaded: list[Document] = []
    empty: list[Path] = []
    for path in FILES:
        try:
            loaded.append(loader.load(path, license="CC-BY-4.0"))
        except EmptyDocumentError:
            empty.append(path)
    return loaded, empty


def test_corpus_is_present() -> None:
    assert len(FILES) == 87


def test_only_section_indexes_can_be_empty() -> None:
    loaded, empty = load_corpus()

    assert {path.name for path in empty} <= {"_index.md"}
    assert len(loaded) >= 70


@pytest.mark.parametrize("leftover", ["{{<", "{{%", ">}}", "%}}", "<!--", "{#"])
def test_no_markup_leftovers(leftover: str) -> None:
    loaded, _ = load_corpus()

    assert [doc.source_path for doc in loaded if leftover in doc.parts[0].text] == []


def test_corpus_splits_into_chunks_within_the_default_limit() -> None:
    loaded, _ = load_corpus()

    chunks = [chunk for doc in loaded for chunk in split_document(doc)]

    assert len(chunks) > len(loaded)
    assert all(len(chunk.content) <= DEFAULT_MAX_CHARS for chunk in chunks)
    assert sum(chunk.section is not None for chunk in chunks) / len(chunks) > 0.8


def test_every_document_has_a_title() -> None:
    loaded, _ = load_corpus()

    assert all(doc.title and doc.title != Path(doc.source_path).stem for doc in loaded)


def test_demo_corpus_is_present() -> None:
    assert [path.name for path in DEMO_FILES] == [
        "cambios-y-garantias.md",
        "facturacion.md",
        "formas-de-pago.md",
        "horarios-y-entregas.md",
    ]


@pytest.mark.parametrize("path", DEMO_FILES, ids=lambda path: path.stem)
def test_demo_corpus_is_declared_fictitious_but_the_notice_is_not_ingested(path: Path) -> None:
    document = MarkdownLoader().load(path, license="MIT")

    assert "\naviso: Negocio ficticio." in path.read_text(encoding="utf-8")
    assert "ficticio" not in document.title + document.parts[0].text


@pytest.mark.parametrize("path", DEMO_FILES, ids=lambda path: path.stem)
def test_demo_corpus_has_one_citable_fragment_per_section(path: Path) -> None:
    chunks = split_document(MarkdownLoader().load(path, license="MIT"))

    sections = [chunk.section for chunk in chunks]
    assert len(sections) >= 3
    assert None not in sections and len(set(sections)) == len(sections)
