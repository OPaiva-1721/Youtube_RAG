CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE videos (
  id                TEXT PRIMARY KEY,               -- videoId do YouTube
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
