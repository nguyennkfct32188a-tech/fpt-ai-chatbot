"""Nối với AI của chatbot gốc: cùng model, cùng thư viện openai, cùng API key."""

import re
import time
from functools import lru_cache
from typing import NamedTuple, TypeVar

import openai
from pydantic import BaseModel, ValidationError

import config

MAX_ATTEMPTS = 4

Schema = TypeVar("Schema", bound=BaseModel)


class AIError(Exception):
    """Lỗi từ AI, nội dung là câu giải thích tiếng Việt để hiện cho người dùng."""


class AIReply(NamedTuple):
    text: str
    model: str


def _client():
    return _client_for(config.API_KEY)


@lru_cache
def _client_for(api_key):
    return openai.OpenAI(
        api_key=api_key,
        base_url=config.ENGINE.url,
        timeout=config.ENGINE.timeout,
        max_retries=0,
    )


def run_existing_ai(
    prompt: str, system: str = "", schema: type[BaseModel] | None = None, history: list[dict] = ()
) -> AIReply:
    """Gửi một yêu cầu cho AI. Có schema thì AI trả về JSON đúng khuôn đó."""
    if not config.API_KEY:
        raise AIError("Chưa có GEMINI_API_KEY. Hãy mở chatbot gốc và nhập key một lần.")
    messages = [*history, {"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    options = {}
    if schema:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
        }

    for attempt in range(MAX_ATTEMPTS):
        errors = []
        for model, reasoning_effort in config.ENGINE.models:
            try:
                response = _client().chat.completions.create(
                    model=model, messages=messages, reasoning_effort=reasoning_effort, **options
                )
            except (
                openai.RateLimitError,
                openai.NotFoundError,
                openai.InternalServerError,
                openai.APIConnectionError,
            ) as error:
                errors.append(error)  # thử model dự phòng
                continue
            except openai.OpenAIError as error:
                raise AIError(_explain(error)) from error
            text = (response.choices[0].message.content or "") if response.choices else ""
            if text.strip():
                return AIReply(text, model)
        if not errors:
            raise AIError("AI trả về kết quả rỗng. Hãy thử lại.")
        delay = max(map(_retry_delay, errors))
        if delay == 0 or attempt == MAX_ATTEMPTS - 1:
            raise AIError(_explain(errors[0])) from errors[0]
        time.sleep(delay)


def _retry_delay(error):
    """Số giây nên chờ rồi thử lại, 0 nếu có chờ cũng vô ích."""
    if isinstance(error, openai.InternalServerError):
        return 5
    if isinstance(error, openai.RateLimitError) and "PerDay" not in error.response.text:
        # Gói miễn phí chỉ cho 15 lượt mỗi phút, Gemini báo luôn cần chờ bao lâu
        told = re.search(r"retry in ([\d.]+)s", error.response.text)
        return min(60, float(told.group(1)) + 1) if told else 15
    return 0


def ask_json(prompt: str, system: str, schema: type[Schema]) -> tuple[Schema, str]:
    """Hỏi AI và trả về (dữ liệu đúng khuôn, tên model đã trả lời)."""
    for _ in range(2):
        reply = run_existing_ai(prompt, system, schema)
        try:
            return schema.model_validate_json(reply.text), reply.model
        except ValidationError:
            continue
    raise AIError("AI trả lời không đúng định dạng. Hãy thử lại.")


def _explain(error):
    if isinstance(error, openai.APITimeoutError):
        return "AI trả lời quá lâu. Hãy thử lại sau."
    if isinstance(error, openai.APIConnectionError):
        if config.ENGINE_NAME == "ollama":
            return "Ollama chưa chạy. Hãy mở Ollama từ menu Start."
        return "Không kết nối được với Gemini. Hãy kiểm tra mạng Internet."
    if isinstance(error, openai.RateLimitError):
        return "Đã hết lượt Gemini miễn phí. Hãy chờ vài phút; nếu vẫn lỗi thì mai thử lại."
    if isinstance(error, openai.InternalServerError):
        return "Máy chủ AI đang quá tải. Hãy thử lại sau vài phút."
    if isinstance(error, openai.APIStatusError):
        # Gemini báo key sai bằng lỗi 400, không phải 401
        if error.status_code in (401, 403) or "API key" in error.response.text:
            return "API key không đúng hoặc đã bị khóa. Hãy kiểm tra GEMINI_API_KEY."
        return f"AI báo lỗi {error.status_code}."
    return "Có lỗi khi gọi AI."
