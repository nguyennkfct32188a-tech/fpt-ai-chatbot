"""Cấu hình của backend. API key chỉ nằm ở đây, không bao giờ gửi xuống trình duyệt."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DASHBOARD_DIR = PROJECT_DIR / "dashboard"
CHATBOT_DIR = PROJECT_DIR.parent / "project test 3" / "Ai FPT" / "chatbox"
LOG_DIR = BACKEND_DIR / "research_logs"
DB_PATH = LOG_DIR / "research.db"

# Dùng chung key với chatbot gốc. Nếu có backend/.env thì file đó được ưu tiên.
# Bản trên mạng không có file nào cả mà lấy key từ biến môi trường.
ENV = {name: os.environ[name] for name in ("GEMINI_API_KEY", "AI_ENGINE") if os.environ.get(name)} | {
    name: value
    for path in (CHATBOT_DIR / ".env", BACKEND_DIR / ".env")
    for name, value in dotenv_values(path).items()
    if value
}


@dataclass(frozen=True)
class Engine:
    url: str
    models: tuple[tuple[str, str], ...]  # (model, mức suy nghĩ), model sau là dự phòng
    timeout: int  # giây
    chunk_chars: int  # độ dài mỗi đoạn khi tài liệu dài
    chat_chars: int  # độ dài bài học gửi kèm khi trò chuyện
    parallel: int  # số đoạn phân tích cùng lúc


# Đúng các model mà chatbot gốc (LHP_Ai_chatbot.py) đang dùng. tests/test_api.py kiểm tra điều này.
ENGINES = {
    "gemini": Engine(
        url="https://generativelanguage.googleapis.com/v1beta/openai/",
        models=(("gemini-3.5-flash-lite", "minimal"), ("gemini-4-hydrogen", "low")),
        timeout=60,
        chunk_chars=12_000,
        chat_chars=100_000,
        parallel=3,
    ),
    "ollama": Engine(
        url="http://127.0.0.1:11434/v1/",
        models=(("fpt-chatbot", "none"),),
        timeout=300,
        chunk_chars=4_000,
        chat_chars=8_000,
        parallel=1,
    ),
}
ENGINE_NAME = ENV.get("AI_ENGINE", "gemini")
ENGINE = ENGINES[ENGINE_NAME]
# Ollama không cần key, nhưng thư viện openai bắt buộc phải có một giá trị
API_KEY = "ollama" if ENGINE_NAME == "ollama" else ENV.get("GEMINI_API_KEY", "").strip()

# Ai được gọi backend: dashboard (cùng địa chỉ) và đúng tiện ích này (mã cố định nhờ "key" trong manifest)
EXTENSION_ORIGIN = "chrome-extension://kalnkcmlbndpljmgmomjbpiidoajhgpk"
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
# Chỉ nhận nội dung lấy từ các trang này (hoặc do người dùng tự dán vào dashboard)
ALLOWED_SITES = {"fsc-edunext.fpt.edu.vn"}

CHATBOT_PORT = 8501  # chatbot gốc, được nhúng vào trang Chat của dashboard

MIN_CONTENT_CHARS = 30
MAX_CONTENT_CHARS = 120_000
MAX_BODY_BYTES = 1_000_000
MAX_WAITING_JOBS = 5
