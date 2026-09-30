"""Links para o YouTube e formatação de horários."""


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
