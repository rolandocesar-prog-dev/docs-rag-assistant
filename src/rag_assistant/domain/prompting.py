"""Prompt con fragmentos numerados y validación de las citas de la respuesta (RF-02, RF-03)."""

import re
import unicodedata
from collections.abc import Sequence

from rag_assistant.domain.answer import Answer, Citation
from rag_assistant.domain.retrieval import RetrievedChunk

NOT_FOUND = "No encontré información sobre eso en la documentación."
DEFAULT_TOPIC = "la documentación de Kubernetes"
EXCERPT_CHARS = 200

# `[2]`, `[1, 3]`: una marca con uno o más números separados por comas.
_CITATION = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_HEADING_LINE = re.compile(r"^#{1,6}[ \t].*$", re.MULTILINE)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_NOT_FOUND_PHRASE = re.compile(re.escape(NOT_FOUND.rstrip(".")) + r"\.?", re.IGNORECASE)
# Rechazo con otras palabras: una frase habla de las fuentes y niega que cubran el tema.
_FIRST_SENTENCE = re.compile(r"^.*?(?:[.!?](?=\s|$)|\n|$)", re.DOTALL)
_SOURCES = re.compile(r"\b(?:documentaci[oó]n|documentos?|fragmentos?|contexto)\b", re.IGNORECASE)
_NOT_COVERED = re.compile(
    r"\bno\s+(?:se\s+)?(?:contienen?|incluyen?|mencionan?|proporcionan?|ofrecen?|describen?|"
    r"explican?|tratan?|abordan?|detallan?|especifican?|cubren?|encontr[eé])\b",
    re.IGNORECASE,
)
# Frases de la respuesta: hasta un signo de cierre seguido de espacio, un salto de línea o el final.
_SENTENCES = re.compile(r".+?(?:[.!?](?=\s|$)|\n|$)", re.DOTALL)
_WORD = re.compile(r"[a-záéíóúüñ]+", re.IGNORECASE)
# Palabras vacías frecuentes en las preguntas; no indican de qué trata la pregunta.
_STOPWORDS = frozenset(
    {
        "como",
        "cual",
        "cuales",
        "cuando",
        "donde",
        "entre",
        "esta",
        "estas",
        "este",
        "estos",
        "hace",
        "hacer",
        "hago",
        "para",
        "pasa",
        "puedo",
        "sobre",
        "tengo",
        "tiene",
        "todo",
        "todos",
        "unas",
        "unos",
    }
)
# Fracción mínima de palabras de la pregunta que debe repetir un rechazo en una frase posterior.
_QUESTION_OVERLAP = 0.5


def system_prompt(topic: str = DEFAULT_TOPIC) -> str:
    """Instrucciones al modelo. Solo cambia `topic`: de qué tratan los documentos.

    El resto es fijo porque de él dependen las citas y la detección de rechazos.
    """
    return (
        f"Eres un asistente que responde preguntas sobre {topic}. "
        "Responde en español, en 2 a 5 frases, usando SOLO la información de los fragmentos "
        "numerados. Cita cada afirmación con el número del fragmento entre corchetes, por ejemplo "
        "[1] o [2][3]. Si los fragmentos no contienen la respuesta, responde exactamente: "
        f"«{NOT_FOUND}»"
    )


def not_found_answer() -> Answer:
    return Answer(text=NOT_FOUND, citations=(), found=False)


def build_prompt(question: str, retrieved: Sequence[RetrievedChunk]) -> str:
    """Mensaje de usuario: fragmentos numerados desde 1, con título y sección, y la pregunta."""
    blocks = [
        f"[{number}] Documento: {item.document_title}\n"
        + (f"Sección: {item.chunk.section}\n" if item.chunk.section else "")
        + item.chunk.content
        for number, item in enumerate(retrieved, start=1)
    ]
    return "Fragmentos:\n\n" + "\n\n".join(blocks) + f"\n\nPregunta: {question}"


def parse_answer(text: str, retrieved: Sequence[RetrievedChunk], *, question: str = "") -> Answer:
    """Valida las citas del modelo. Sin ninguna cita válida, la respuesta no está fundamentada.

    Con `question`, también detecta rechazos en frases posteriores que repiten la pregunta.
    """
    cited: set[int] = set()

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(n) for n in match.group(1).split(",")]
        valid = [n for n in numbers if 1 <= n <= len(retrieved)]
        cited.update(valid)
        return "".join(f"[{n}]" for n in valid)

    cleaned = _CITATION.sub(keep_valid, text)
    if not cited or is_refusal(cleaned, question):
        return not_found_answer()
    cleaned = _NOT_FOUND_PHRASE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    citations = tuple(_citation(number, retrieved[number - 1]) for number in sorted(cited))
    return Answer(text=cleaned, citations=citations, found=True)


def is_refusal(text: str, question: str = "") -> bool:
    """Las fuentes no cubren la pregunta (p. ej. «no contiene…»).

    Cuenta la primera frase y, si se conoce la pregunta, cualquier frase posterior sin citas que
    repita la mayoría de sus palabras: así una salvedad citada o sobre otro tema no anula la
    respuesta.
    """
    sentences = [s.strip() for s in _SENTENCES.findall(text.strip()) if s.strip()]
    if not sentences:
        return False
    if _denies_coverage(sentences[0]):
        return True
    keys = _content_keys(question)
    return bool(keys) and any(
        _denies_coverage(sentence)
        and not _CITATION.search(sentence)
        and len(keys & _content_keys(sentence)) / len(keys) >= _QUESTION_OVERLAP
        for sentence in sentences[1:]
    )


def _denies_coverage(sentence: str) -> bool:
    return bool(_SOURCES.search(sentence) and _NOT_COVERED.search(sentence))


def _content_keys(text: str) -> set[str]:
    """Palabras de contenido sin tildes, por sus 5 primeras letras (repartir ~ reparto)."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return {word[:5] for word in _WORD.findall(plain) if len(word) >= 4 and word not in _STOPWORDS}


def _citation(number: int, item: RetrievedChunk) -> Citation:
    return Citation(
        id=number,
        document=item.document_title,
        section=item.chunk.section,
        page=item.chunk.page,
        source_path=item.source_path,
        excerpt=excerpt(item.chunk.content),
    )


def excerpt(content: str, limit: int = EXCERPT_CHARS) -> str:
    """Comienzo del fragmento sin encabezados ni URL de enlaces, cortado en un límite de palabra."""
    flat = " ".join(_MARKDOWN_LINK.sub(r"\1", _HEADING_LINE.sub("", content)).split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,.;:") + "…"
