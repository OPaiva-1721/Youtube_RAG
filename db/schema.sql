CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE channels (
  id         TEXT PRIMARY KEY,                      -- ID do canal no YouTube (UC...)
  title      TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE videos (
  id                TEXT PRIMARY KEY,               -- videoId do YouTube
  channel_id        TEXT NOT NULL REFERENCES channels(id),
  title             TEXT NOT NULL,
  published_at      TIMESTAMPTZ NOT NULL,
  duration_s        INT,
  status            TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'done', 'failed')),
  error             TEXT,                           -- motivo da falha quando status = 'failed'
  transcript_source TEXT
                    CHECK (transcript_source IN ('manual', 'auto', 'whisper')),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
  id          BIGSERIAL PRIMARY KEY,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  chunk_index INT  NOT NULL,                        -- ordem do chunk dentro do vídeo
  start_s     REAL NOT NULL,
  end_s       REAL NOT NULL,
  text        TEXT NOT NULL,
  embedding   vector(1024) NOT NULL,
  tsv         tsvector GENERATED ALWAYS AS (to_tsvector('portuguese', text)) STORED,
  UNIQUE (video_id, chunk_index)                    -- o banco também recusa chunk duplicado
);

CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON chunks USING gin (tsv);

-- Fase 2A: jobs de ingestão. O status guardado só cobre a listagem; o andamento
-- (running/done) é calculado a cada leitura a partir do status dos vídeos.
CREATE TABLE jobs (
  id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  channel_id   TEXT NOT NULL REFERENCES channels(id),
  max_videos   INT  NOT NULL CHECK (max_videos BETWEEN 1 AND 500),
  retry_failed BOOLEAN NOT NULL DEFAULT false,
  status       TEXT NOT NULL DEFAULT 'queued'
               CHECK (status IN ('queued', 'listing', 'listed', 'failed')),
  error        TEXT,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE job_videos (
  job_id   UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  PRIMARY KEY (job_id, video_id)
);

-- Área de apoio entre as etapas: cada etapa guarda aqui o que produziu, e o retry da etapa
-- seguinte não repete as anteriores. A linha some quando os chunks finais são gravados.
CREATE TABLE video_work (
  video_id          TEXT PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
  transcript_source TEXT CHECK (transcript_source IN ('manual', 'auto', 'whisper')),
  segments          JSONB,
  chunks            JSONB
);
