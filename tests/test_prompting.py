from uuid import uuid4

import pytest

from rag_assistant.domain.chunk import Chunk
from rag_assistant.domain.prompting import (
    NOT_FOUND,
    build_prompt,
    excerpt,
    is_refusal,
    parse_answer,
    system_prompt,
)
from rag_assistant.domain.retrieval import RetrievedChunk


def retrieved(
    content: str, section: str | None, *, title: str = "Pods", page: int | None = None
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(uuid4(), 0, content, section=section, page=page),
        document_title=title,
        source_path=f"concepts/{title.lower()}.md",
        score=0.7,
    )


CONTEXT = [
    retrieved("## ¿Qué es un Pod?\n\nUn Pod agrupa contenedores.", "Pods > ¿Qué es un Pod?"),
    retrieved("Los Pods comparten red y almacenamiento.", None),
    retrieved("Un Deployment gestiona réplicas.", "Deployment", title="Deployment", page=3),
]


# Las medidas con rag-eval (design.md, sección 8): cambiarlas obliga a volver a evaluar.
DEFAULT_INSTRUCTIONS = (
    "Eres un asistente que responde preguntas sobre la documentación de Kubernetes. Responde en "
    "español, en 2 a 5 frases, usando SOLO la información de los fragmentos numerados. Cita cada "
    "afirmación con el número del fragmento entre corchetes, por ejemplo [1] o [2][3]. Si los "
    "fragmentos no contienen la respuesta, responde exactamente: «No encontré información sobre "
    "eso en la documentación.»"
)


def test_default_instructions_are_the_evaluated_ones() -> None:
    assert system_prompt() == DEFAULT_INSTRUCTIONS
    assert NOT_FOUND in system_prompt()


def test_configuring_the_topic_keeps_the_rest_of_the_instructions() -> None:
    topic = "los documentos de una ferretería"

    assert system_prompt(topic) == DEFAULT_INSTRUCTIONS.replace(
        "la documentación de Kubernetes", topic
    )


def test_prompt_numbers_fragments_with_title_and_section() -> None:
    prompt = build_prompt("¿Qué es un Pod?", CONTEXT)

    assert prompt.startswith(
        "Fragmentos:\n\n[1] Documento: Pods\nSección: Pods > ¿Qué es un Pod?\n## ¿Qué es"
    )
    assert "\n\n[2] Documento: Pods\nLos Pods comparten" in prompt
    assert "\n\n[3] Documento: Deployment\nSección: Deployment\nUn Deployment" in prompt
    assert prompt.endswith("\n\nPregunta: ¿Qué es un Pod?")


def test_valid_answer_keeps_cited_sources_in_order() -> None:
    answer = parse_answer("Un Pod agrupa contenedores [1] que comparten red [2][1].", CONTEXT)

    assert answer.found
    assert answer.text == "Un Pod agrupa contenedores [1] que comparten red [2][1]."
    assert [c.id for c in answer.citations] == [1, 2]
    first = answer.citations[0]
    assert (first.document, first.section, first.source_path) == (
        "Pods",
        "Pods > ¿Qué es un Pod?",
        "concepts/pods.md",
    )
    assert first.excerpt == "Un Pod agrupa contenedores."


@pytest.mark.parametrize(
    ("text", "expected_text", "expected_ids"),
    [
        ("Gestiona réplicas [3, 1].", "Gestiona réplicas [3][1].", [1, 3]),
        ("Gestiona réplicas [3][7].", "Gestiona réplicas [3].", [3]),
        ("Agrupa contenedores [0] y réplicas [3].", "Agrupa contenedores y réplicas [3].", [3]),
        ("Agrupa contenedores [ 2 , 9 ].", "Agrupa contenedores [2].", [2]),
    ],
    ids=["coma", "inexistente", "cero", "espacios"],
)
def test_invalid_citation_numbers_are_removed(
    text: str, expected_text: str, expected_ids: list[int]
) -> None:
    answer = parse_answer(text, CONTEXT)

    assert answer.text == expected_text
    assert [c.id for c in answer.citations] == expected_ids


@pytest.mark.parametrize(
    "text",
    [
        NOT_FOUND,
        "Un Pod agrupa contenedores, sin citar nada.",
        "Según el fragmento [8], un Pod agrupa contenedores.",
        "",
    ],
    ids=["rechazo", "sin-citas", "solo-citas-invalidas", "vacia"],
)
def test_answers_without_valid_citations_become_not_found(text: str) -> None:
    answer = parse_answer(text, CONTEXT)

    assert (answer.found, answer.text, answer.citations) == (False, NOT_FOUND, ())


def test_not_found_phrase_is_dropped_when_there_are_valid_citations() -> None:
    answer = parse_answer(f"Un Pod agrupa contenedores [1].\n\n{NOT_FOUND}", CONTEXT)

    assert answer.found
    assert answer.text == "Un Pod agrupa contenedores [1]."


def test_page_is_kept_for_paginated_sources() -> None:
    [citation] = parse_answer("Gestiona réplicas [3].", CONTEXT).citations

    assert citation.page == 3


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("# Título\n\nTexto   con\nsaltos.", "Texto con saltos."),
        ("Un [objeto](/docs/concepts/objeto/) de la API.", "Un objeto de la API."),
        ("palabra " * 40, "palabra " * 24 + "palabra…"),
        ("x" * 250, "x" * 200 + "…"),
    ],
    ids=["sin-encabezados", "enlace", "corte-en-palabra", "sin-espacios"],
)
def test_excerpt(content: str, expected: str) -> None:
    assert excerpt(content) == expected


@pytest.mark.parametrize(
    "text",
    [
        "La documentación proporcionada no contiene instrucciones sobre cómo instalar Python [4].",
        "Los fragmentos no mencionan cómo guardar contraseñas; solo hablan de tokens [1].",
        "El contexto no explica eso [2]. Sí describe los Pods [1].",
        "No encontré información sobre eso en la documentación [1].",
        # Reales de qwen3.5:4b con «los documentos de una ferretería» como tema.
        "No encontré información sobre si la ferretería hace descuentos a constructoras en los "
        "documentos proporcionados. Los fragmentos disponibles solo describen las formas de pago, "
        "específicamente que los productos a pedido requieren un anticipo del 50% [1].",
        "No encontré información sobre si realizan instalaciones en los documentos proporcionados "
        "[1][2]. La documentación solo detalla los horarios de entrega [1][2].",
    ],
    ids=["no-contiene", "no-mencionan", "no-explica", "no-encontre", "documentos", "con-citas"],
)
def test_paraphrased_refusals_with_citations_become_not_found(text: str) -> None:
    answer = parse_answer(text, CONTEXT)

    assert (answer.found, answer.text, answer.citations) == (False, NOT_FOUND, ())


@pytest.mark.parametrize(
    "text",
    [
        "Un ConfigMap no proporciona encriptación [1].",
        "Un Pod agrupa contenedores [1]. La documentación no menciona su límite de tamaño.",
        "Según la documentación, un Deployment gestiona réplicas [3].",
        "No, los domingos y feriados no atendemos [1].",
        "No encontré información sobre descuentos, pero sí entregan los sábados [1].",
    ],
    ids=[
        "negacion-sin-fuentes",
        "limite-en-segunda-frase",
        "afirmacion-sobre-fuentes",
        "respuesta-negativa",
        "respuesta-parcial",
    ],
)
def test_answers_that_only_mention_limits_are_kept(text: str) -> None:
    assert parse_answer(text, CONTEXT).found


Q19 = "¿Cómo reparto el tráfico entre varias copias de mi aplicación?"
# Respuesta real de qwen3.5:4b en la evaluación (reporte 2026-11-05-2215).
Q19_ANSWER = (
    "Para distribuir el tráfico entre dominios de falla, las técnicas varían según el proveedor "
    "de la nube y se recomienda revisar la documentación específica del controlador Ingress [1]. "
    "La documentación proporcionada no describe métodos para repartir tráfico entre copias de "
    "una misma aplicación."
)


def test_refusal_in_a_later_sentence_that_repeats_the_question_becomes_not_found() -> None:
    answer = parse_answer(Q19_ANSWER, CONTEXT, question=Q19)

    assert (answer.found, answer.text, answer.citations) == (False, NOT_FOUND, ())


@pytest.mark.parametrize(
    ("text", "question"),
    [
        (Q19_ANSWER, ""),
        (
            "Un Service reparte el tráfico entre los Pods [1]. "
            "La documentación no menciona cómo cifrar ese tráfico.",
            Q19,
        ),
        (
            "Un Pod agrupa contenedores [1]. La documentación no menciona su límite de tamaño.",
            "¿Qué es un Pod?",
        ),
    ],
    ids=["sin-pregunta", "limite-de-otro-tema", "pregunta-corta"],
)
def test_later_sentences_about_other_limits_keep_the_answer(text: str, question: str) -> None:
    assert parse_answer(text, CONTEXT, question=question).found


@pytest.mark.parametrize(
    ("question", "sentence", "expected"),
    [
        (Q19, "Los fragmentos no explican cómo repartir tráfico entre copias.", True),
        (Q19, "Los fragmentos no explican cómo cifrar el tráfico.", False),
        ("¿Cómo funcionan las réplicas?", "El contexto no explica las replicas.", True),
        ("¿Cómo se hace?", "La documentación no lo explica.", False),
    ],
    ids=["repite-la-pregunta", "otro-tema", "sin-tildes", "pregunta-sin-contenido"],
)
def test_is_refusal_in_second_sentence(question: str, sentence: str, expected: bool) -> None:
    assert is_refusal(f"Algo útil [1]. {sentence}", question) is expected


def test_uncited_refusal_after_two_cited_sentences_becomes_not_found() -> None:
    # Otra respuesta real a q19 (reporte 2026-11-11-0002): el rechazo va en la tercera frase.
    text = (
        "Para distribuir el tráfico entre dominios de falla se recomienda revisar el controlador "
        "Ingress [1]. Se pueden usar etiquetas distintas para separar versiones como 'canary' [2]. "
        "Sin embargo, la documentación no detalla métodos específicos para repartir tráfico entre "
        "copias de una misma aplicación sin referirse a proveedores externos."
    )

    assert not parse_answer(text, CONTEXT, question=Q19).found


def test_cited_caveat_that_repeats_the_question_keeps_the_answer() -> None:
    # Respuesta real y correcta a q14 (reporte 2026-11-05-2215): la salvedad final cita fuentes.
    text = (
        "Un StatefulSet gestiona aplicaciones con estado [2]. Un Deployment se usa para réplicas "
        "sin estado [2]. La documentación proporcionada describe los componentes de un "
        "StatefulSet pero no detalla explícitamente las diferencias funcionales entre ambos [3]."
    )
    question = "¿Qué diferencia hay entre un Deployment y un StatefulSet?"

    assert parse_answer(text, CONTEXT, question=question).found


def test_empty_text_is_not_a_refusal() -> None:
    assert is_refusal("   ", Q19) is False
