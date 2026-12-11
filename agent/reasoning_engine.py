"""Bộ lập luận: hiểu tài liệu, trích kiến thức, rút ra kết luận. Mỗi bước là một lần hỏi AI riêng."""

import json
from concurrent.futures import ThreadPoolExecutor

import config
from ai_engine import ask_json
from document_processor import Chunk, outline
from schemas import Extraction, Reasoning, Summary, Understanding
from security import UNTRUSTED_RULE, wrap_untrusted

SYSTEM = (
    "Bạn là AI Research Agent, chuyên phân tích tài liệu học tập. Luôn viết bằng tiếng Việt, rõ ràng, ngắn gọn. "
    "Không bịa nguồn, số liệu hay câu trích dẫn. Không chắc thì nói là chưa đủ dữ liệu. " + UNTRUSTED_RULE
)


def understand(chunks: list[Chunk]) -> tuple[Understanding, str]:
    """Bước 1: tài liệu nói về gì."""
    text = chunks[0].text if len(chunks) == 1 else outline(chunks, config.ENGINE.chunk_chars)
    return ask_json("Hãy xác định tài liệu này nói về gì.\n\n" + wrap_untrusted(text), SYSTEM, Understanding)


def extract(chunks: list[Chunk], on_chunk) -> list[dict]:
    """Bước 2: lấy kiến thức từ từng đoạn, giữ đúng thứ tự tài liệu."""

    def extract_one(chunk):
        place = f" (đoạn {chunk.index + 1}/{len(chunks)})" if len(chunks) > 1 else ""
        prompt = (
            f"Trích kiến thức quan trọng từ tài liệu{place}: khái niệm, định nghĩa, dữ kiện, quy tắc, công thức, "
            "mối quan hệ, điểm cần chú ý, câu hỏi thảo luận (xếp loại note). Chỉ lấy điều có trong tài liệu, "
            "không thêm kiến thức bên ngoài. Mỗi mục phải kèm quote chép nguyên văn, không sửa chữ nào. "
            "Nếu có hai chỗ mâu thuẫn, lấy cả hai.\n\n"
            + wrap_untrusted(chunk.text)
        )
        return ask_json(prompt, SYSTEM, Extraction)[0].items

    items = []
    with ThreadPoolExecutor(max_workers=config.ENGINE.parallel) as pool:
        for done, found in enumerate(pool.map(extract_one, chunks), start=1):
            items += [item.model_dump() for item in found]
            on_chunk(done, len(chunks))
    return [{"id": number, **item} for number, item in enumerate(items, start=1)]


def reason(understanding: dict, knowledge: list[dict]) -> Reasoning:
    """Bước 3: chia nhỏ vấn đề, phân tích và kết luận dựa trên kiến thức đã trích."""
    facts = [{key: item[key] for key in ("id", "kind", "statement", "quote")} for item in knowledge]
    prompt = (
        "Dưới đây là kiến thức đã trích từ một tài liệu. Hãy phân tích vấn đề, chia nó thành các phần nhỏ rồi "
        "rút ra kết luận có căn cứ. Trong analysis, phân tích các vấn đề chính trước, rồi thêm mỗi câu hỏi "
        "thảo luận của tài liệu thành một mục riêng: question là câu hỏi đó, finding là lời giải thích kèm lý do. Nếu tài liệu chưa đủ để giải thích thì dùng "
        "kiến thức nền và mở đầu bằng 'Theo kiến thức nền:'. "
        "Mỗi kết luận phải ghi đúng loại căn cứ (basis) và số thứ tự (id) các mục làm bằng chứng. "
        "Kiến thức bạn tự biết phải ghi là background, không được ghi là document.\n\n"
        f"Thông tin chung: {json.dumps(understanding, ensure_ascii=False)}\n\n"
        + wrap_untrusted(json.dumps(facts, ensure_ascii=False))
    )
    return ask_json(prompt, SYSTEM, Reasoning)[0]


def summarize(chunks: list[Chunk], on_chunk) -> tuple[Summary, str]:
    """Tóm tắt nhanh. Tài liệu dài thì tóm tắt từng đoạn rồi gộp lại."""
    parts = []
    for done, chunk in enumerate(chunks, start=1):
        summary, model = ask_json("Hãy tóm tắt tài liệu này.\n\n" + wrap_untrusted(chunk.text), SYSTEM, Summary)
        parts.append(summary)
        on_chunk(done, len(chunks))
    if len(parts) == 1:
        return parts[0], model
    merged = json.dumps([part.model_dump() for part in parts], ensure_ascii=False)
    prompt = "Đây là tóm tắt từng đoạn của một tài liệu, theo thứ tự. Hãy gộp thành một bản tóm tắt.\n\n"
    return ask_json(prompt + wrap_untrusted(merged), SYSTEM, Summary)
