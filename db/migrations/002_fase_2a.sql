-- Fase 2A: canais, jobs e a área de apoio entre as etapas. Idempotente: pode rodar de novo.
-- Quem aplica é o scripts/migrate.py, que também preenche videos.channel_id dos vídeos que
-- já existem e só então aplica o NOT NULL (por isso a coluna nasce anulável aqui).

CREATE TABLE IF NOT EXISTS channels (
  id         TEXT PRIMARY KEY,
  title      TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE videos ADD COLUMN IF NOT EXISTS channel_id TEXT REFERENCES channels(id);

CREATE TABLE IF NOT EXISTS jobs (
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

CREATE TABLE IF NOT EXISTS job_videos (
  job_id   UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  PRIMARY KEY (job_id, video_id)
);

CREATE TABLE IF NOT EXISTS video_work (
  video_id          TEXT PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
  transcript_source TEXT CHECK (transcript_source IN ('manual', 'auto', 'whisper')),
  segments          JSONB,
  chunks            JSONB
);
