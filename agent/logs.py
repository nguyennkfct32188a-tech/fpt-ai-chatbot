"""Log kỹ thuật dạng JSONL. Không ghi nội dung tài liệu, API key hay cookie."""

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

import config


class JsonFormatter(logging.Formatter):
    def format(self, record):
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "data", {}),
        }
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


logger = logging.getLogger("research_agent")


def setup():
    if logger.handlers:
        return
    config.LOG_DIR.mkdir(exist_ok=True)
    handler = RotatingFileHandler(
        config.LOG_DIR / "agent.jsonl", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
