"""Citações: horários, links para o YouTube e conversão de [n] em [Título, mm:ss](link)."""

import logging
import re
from collections.abc import Sequence
from datetime import date

from langchain_core.documents import Document
from pydantic import BaseModel

log = logging.getLogger(__name__)

DISCLAIMER = (
    "Conteúdo educativo baseado nos vídeos do canal O Investidor Sardinha. Não é recomendação"
    " de investimento e pode estar desatualizado: confira a data de cada fonte."
)

# Um bloco de citações: [3], [1, 3] ou [1][2]. Até dois dígitos, para não confundir com
# anos como [2023]. O grupo 1 guarda o espaço antes do bloco; o grupo 2, o bloco.
_GROUP = r"\[\d{1,2}(?:\s*,\s*\d{1,2})*\]"
_CITATION_RUN = re.compile(rf"(\s*)({_GROUP}(?:\s*{_GROUP})*)")
_NUMBER = re.compile(r"\d{1,2}")


class Source(BaseModel):
    video_id: str
    title: str
    published_at: date
    start_s: float
    timestamp: str
    url: str


def format_timestamp(seconds: float) -> str:
    """754.9 → '12:34'; a partir de 1 hora, 3725 → '1:02:05'."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def youtube_url(video_id: str, start_s: float) -> str:
    """Link para o trecho, 2 s antes do início para não começar no meio da palavra."""
    return f"https://youtube.com/watch?v={video_id}&t={max(0, int(start_s) - 2)}s"


def cited_numbers(answer: str) -> list[int]:
    """Números citados, na ordem em que aparecem (com repetições)."""
    return [
        int(number)
        for run in _CITATION_RUN.finditer(answer)
        for number in _NUMBER.findall(run.group(2))
    ]


def has_valid_citation(answer: str, n_documents: int) -> bool:
    return any(1 <= n <= n_documents for n in cited_numbers(answer))


def to_source(document: Document) -> Source:
    meta = document.metadata
    return Source(
        video_id=meta["video_id"],
        title=meta["title"],
        published_at=meta["published_at"].date(),
        start_s=meta["start_s"],
        timestamp=format_timestamp(meta["start_s"]),
        url=youtube_url(meta["video_id"], meta["start_s"]),
    )


def _link(source: Source) -> str:
    title = source.title.replace("[", "\\[").replace("]", "\\]")  # não quebra o link Markdown
    return f"[{title}, {source.timestamp}]({source.url})"


def render_answer(answer: str, documents: Sequence[Document]) -> tuple[str, list[Source]]:
    """Troca cada [n] por [Título, mm:ss](link) e lista as fontes, na ordem da 1ª citação."""
    sources = [to_source(document) for document in documents]
    cited: list[int] = []

    def replace(match: re.Match[str]) -> str:
        numbers = list(dict.fromkeys(int(n) for n in _NUMBER.findall(match.group(2))))
        valid = [n for n in numbers if 1 <= n <= len(sources)]
        if len(valid) < len(numbers):
            log.warning("Citação de fonte inexistente removida: %s", match.group(2))
        for n in valid:
            if n not in cited:
                cited.append(n)
        if not valid:
            return ""  # remove o bloco e o espaço antes dele
        return match.group(1) + " ".join(_link(sources[n - 1]) for n in valid)

    text = _CITATION_RUN.sub(replace, answer)
    return text, [sources[n - 1] for n in cited]
