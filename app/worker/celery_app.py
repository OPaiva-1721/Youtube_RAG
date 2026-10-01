"""O app do Celery: broker, filas e a configuração comum dos workers.

Decisões (spec 2026-10-01, validação V6):
- uma fila por etapa, e um worker por fila (scripts/run_workers.py);
- `acks_late`: a mensagem só é confirmada depois que a tarefa termina;
- `visibility_timeout` explícito: numa queda brusca do worker, o Redis só reentrega a mensagem
  depois desse prazo. Tarefas agendadas para o futuro (retry com espera) também ficam
  "não confirmadas" até a hora de rodar, então nenhuma espera pode passar do prazo. O prazo é
  de 4 h (Fase 2C) porque a transcrição do Whisper roda por dezenas de minutos;
- sem result backend: o estado de tudo vive no Postgres.
"""

import logging

import truststore
from celery import Celery
from celery.signals import worker_init
from kombu import Queue

from app.config import Settings

QUEUES = ("list", "transcribe", "whisper", "chunk", "embed")
# 4 h: a tarefa do Whisper pode levar dezenas de minutos EM EXECUÇÃO, e o Redis conta a tarefa
# em execução como "não confirmada" (acks_late) até o fim. Custo: depois de uma queda brusca do
# worker, a reentrega só vem depois de 4 h (reenviar o canal resolve na hora).
VISIBILITY_TIMEOUT_S = 14400
MAX_COUNTDOWN_S = 1200  # 20 min: a maior espera de um retry, abaixo do visibility_timeout

settings = Settings()

celery_app = Celery("pergunte_ao_canal", broker=settings.redis_url, include=["app.worker.tasks"])
celery_app.conf.update(
    task_queues=[Queue(name) for name in QUEUES],
    task_default_queue="list",
    task_routes={
        "list_channel": {"queue": "list"},
        "transcribe_video": {"queue": "transcribe"},
        "whisper_video": {"queue": "whisper"},  # fila própria: não trava as legendas
        "chunk_video": {"queue": "chunk"},
        "embed_video": {"queue": "embed"},
    },
    task_acks_late=True,
    task_ignore_result=True,
    worker_prefetch_multiplier=1,  # uma tarefa por vez por worker: não reserva trabalho à toa
    task_serializer="json",
    accept_content=["json"],
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": VISIBILITY_TIMEOUT_S,
        "socket_connect_timeout": 3,  # Redis fora do ar: falha rápido, em vez de travar
    },
)


@worker_init.connect
def _prepare_worker(**kwargs: object) -> None:
    # Rede com inspeção de TLS: usa os certificados do sistema (como os outros pontos de entrada).
    truststore.inject_into_ssl()
    # Os módulos do projeto mostram INFO; o Celery e as bibliotecas ficam em WARNING.
    logging.getLogger("app").setLevel(logging.INFO)
