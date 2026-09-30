import math

import pytest
import truststore
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings
from app.rag.embed import EMBEDDING_DIM, build_embeddings

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def embeddings() -> HuggingFaceEmbeddings:
    truststore.inject_into_ssl()  # o download passa pela rede com inspeção de TLS
    settings = Settings()
    return build_embeddings(settings.embedding_model, settings.embedding_batch_size)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_vectors_have_1024_dimensions_and_unit_length(embeddings: HuggingFaceEmbeddings) -> None:
    vector = embeddings.embed_query("O que é CDB?")
    assert len(vector) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(_dot(vector, vector)), 1.0, rel_tol=1e-3)


def test_related_text_is_closer_than_unrelated(embeddings: HuggingFaceEmbeddings) -> None:
    question, related, unrelated = embeddings.embed_documents(
        [
            "Vale a pena investir em CDB?",
            "O CDB é um título de renda fixa emitido por bancos.",
            "A receita de bolo de cenoura leva três ovos.",
        ]
    )
    assert _dot(question, related) > _dot(question, unrelated)
