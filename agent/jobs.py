"""Chạy việc lâu ở phía sau, để trình duyệt hỏi tiến độ thay vì phải chờ một yêu cầu thật dài."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import config
from ai_engine import AIError
from logs import logger

KEEP_JOBS = 50


class QueueFull(Exception):
    pass


class Cancelled(Exception):
    """Người dùng đã xóa nghiên cứu khi nó đang chạy."""


@dataclass
class Job:
    id: str
    kind: str
    research_id: str | None
    status: str = "running"  # running | completed | failed
    stage: str = "Đang chờ tới lượt"
    progress: int = 0
    error: str | None = None
    result: object = None  # câu trả lời khi trò chuyện, hoặc báo cáo ở bản trên mạng


# Mỗi lúc chỉ chạy một nghiên cứu, để không vượt giới hạn của gói AI miễn phí. Trò chuyện thì không phải chờ.
_pool = ThreadPoolExecutor(max_workers=1)
_chat_pool = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, Job] = {}


def submit(kind, work, research_id=None, on_error=None) -> dict:
    """work(report) là việc cần làm, gọi report(tên_bước, phần_trăm) để báo tiến độ."""
    if sum(job.status == "running" for job in _jobs.values()) >= config.MAX_WAITING_JOBS:
        raise QueueFull
    job = Job(uuid.uuid4().hex, kind, research_id)
    _jobs[job.id] = job
    for old in list(_jobs.values())[:-KEEP_JOBS]:
        if old.status != "running":
            del _jobs[old.id]
    (_chat_pool if kind == "chat" else _pool).submit(_run, job, work, on_error)
    return asdict(job)


def get(job_id) -> dict | None:
    job = _jobs.get(job_id)
    return asdict(job) if job else None


def find_running(research_id) -> dict | None:
    for job in list(_jobs.values()):
        if job.research_id == research_id and job.status == "running":
            return asdict(job)
    return None


def _run(job, work, on_error):
    def report(stage, progress):
        job.stage, job.progress = stage, progress

    try:
        job.result = work(report)
    except Exception as error:
        if isinstance(error, AIError):
            message = str(error)
            logger.warning("ai_error", extra={"data": {"job": job.kind, "error": message}})
        elif isinstance(error, Cancelled):
            message = "Đã hủy."
        else:
            message = "Lỗi ngoài dự kiến trong máy chủ. Hãy thử lại."
            logger.exception("job_crashed", extra={"data": {"job": job.kind}})
        if on_error:
            on_error(message)
        job.error, job.status = message, "failed"
    else:
        report("Hoàn thành", 100)
        job.status = "completed"
