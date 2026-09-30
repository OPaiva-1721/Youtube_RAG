"""Embeddings com o BAAI/bge-m3, rodando localmente na CPU via sentence-transformers."""

from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_DIM = 1024  # tamanho do vetor do bge-m3; precisa bater com vector(1024) no schema


def build_embeddings(model_name: str, batch_size: int) -> HuggingFaceEmbeddings:
    """Carrega o modelo. A primeira execução baixa cerca de 2,3 GB para o cache do Hugging Face."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        # Vetores normalizados: a distância de cosseno do pgvector vira só 1 - produto interno.
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
    )
