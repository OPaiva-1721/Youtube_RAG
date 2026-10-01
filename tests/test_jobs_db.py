from uuid import UUID, uuid4

import psycopg
import pytest

from app.ingest.jobs import (
    JobRow,
    create_job,
    derive_status,
    get_job,
    job_progress,
    link_videos,
    set_job_status,
)

pytestmark = pytest.mark.db


def video(db: psycopg.Connection, video_id: str, status: str = "pending") -> None:
    db.execute(
        "INSERT INTO videos (id, title, published_at, channel_id, status)"
        " VALUES (%s, %s, now(), 'UCtest', %s)",
        (video_id, f"Vídeo {video_id}", status),
    )


@pytest.mark.parametrize(
    ("stored", "pending", "expected"),
    [
        ("queued", 0, "queued"),
        ("listing", 5, "listing"),
        ("failed", 0, "failed"),
        ("listed", 3, "running"),
        ("listed", 0, "done"),
    ],
)
def test_derive_status(stored: str, pending: int, expected: str) -> None:
    assert derive_status(stored, pending) == expected


def test_create_job_returns_a_uuid_and_starts_queued(db: psycopg.Connection) -> None:
    job_id = create_job(db, "UCtest", 50, retry_failed=True)
    assert isinstance(job_id, UUID)
    assert get_job(db, job_id) == JobRow(job_id, "UCtest", 50, True)
    progress = job_progress(db, job_id)
    assert (progress.status, progress.total, progress.pending) == ("queued", 0, 0)


def test_get_job_and_progress_of_an_unknown_job_are_none(db: psycopg.Connection) -> None:
    assert get_job(db, uuid4()) is None
    assert job_progress(db, uuid4()) is None


def test_progress_counts_videos_by_status(db: psycopg.Connection) -> None:
    for video_id, status in [("a", "done"), ("b", "failed"), ("c", "pending"), ("d", "pending")]:
        video(db, video_id, status)
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    link_videos(db, job_id, ["a", "b", "c", "d"])
    set_job_status(db, job_id, "listed")
    progress = job_progress(db, job_id)
    assert (progress.total, progress.done, progress.failed, progress.pending) == (4, 1, 1, 2)
    assert progress.status == "running"
    assert (progress.channel_id, progress.channel_title) == ("UCtest", "Canal de teste")


def test_job_is_done_when_nothing_is_pending_even_with_failures(db: psycopg.Connection) -> None:
    video(db, "a", "done")
    video(db, "b", "failed")
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    link_videos(db, job_id, ["a", "b"])
    set_job_status(db, job_id, "listed")
    progress = job_progress(db, job_id)
    assert (progress.status, progress.failed) == ("done", 1)


def test_progress_follows_the_video_status_without_any_counter(db: psycopg.Connection) -> None:
    video(db, "a")
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    link_videos(db, job_id, ["a"])
    set_job_status(db, job_id, "listed")
    assert job_progress(db, job_id).status == "running"
    db.execute("UPDATE videos SET status = 'done' WHERE id = 'a'")
    assert job_progress(db, job_id).status == "done"


def test_a_failed_listing_keeps_the_error_message(db: psycopg.Connection) -> None:
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    set_job_status(db, job_id, "failed", "cota esgotada")
    progress = job_progress(db, job_id)
    assert (progress.status, progress.error) == ("failed", "cota esgotada")


def test_linking_the_same_video_twice_is_harmless(db: psycopg.Connection) -> None:
    video(db, "a")
    job_id = create_job(db, "UCtest", 10, retry_failed=False)
    link_videos(db, job_id, ["a"])
    link_videos(db, job_id, ["a"])
    assert db.execute("SELECT count(*) FROM job_videos").fetchone() == (1,)


def test_two_jobs_sharing_a_video_both_see_its_status(db: psycopg.Connection) -> None:
    video(db, "a", "done")
    first = create_job(db, "UCtest", 10, retry_failed=False)
    second = create_job(db, "UCtest", 10, retry_failed=False)
    for job_id in (first, second):
        link_videos(db, job_id, ["a"])
        set_job_status(db, job_id, "listed")
    assert job_progress(db, first).done == job_progress(db, second).done == 1
