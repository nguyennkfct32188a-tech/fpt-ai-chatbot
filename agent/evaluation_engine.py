"""Chấm điểm báo cáo theo 6 tiêu chí.

Để AI không tự khen mình, 3 tiêu chí do máy đo (so với tài liệu gốc), 2 tiêu chí do AI chấm, 1 tiêu chí
lấy trung bình cả hai. Điểm chỉ là ước lượng, nên người dùng còn có thể tự chấm để so sánh.
"""

import json
from statistics import mean

from ai_engine import AIError, ask_json
from reasoning_engine import SYSTEM
from schemas import CRITERIA, QualityReview
from security import wrap_untrusted

ERRORS = {
    "quote_not_found": "Trích dẫn không có trong tài liệu",
    "no_evidence": "Kết luận thiếu bằng chứng",
    "contradicted": "Kết luận trái với tài liệu",
    "unknown_number": "Con số không có trong tài liệu",
}
SOURCE_PARTS = 8  # chia tài liệu thành mấy phần để xem báo cáo có bỏ sót phần nào không
MAX_JUDGE_CHARS = 12_000

_SUPPORT = {"supported": 1, "partial": 0.5}


def count_errors(result: dict) -> dict[str, int]:
    conclusions = result["conclusions"]
    return {
        "quote_not_found": sum(not item["location"] for item in result["knowledge"]),
        "no_evidence": sum(not c["evidence_ids"] and c["claimed_basis"] != "background" for c in conclusions),
        "contradicted": sum(c["verdict"] == "contradicted" for c in conclusions),
        "unknown_number": sum(bool(c["unknown_numbers"]) for c in conclusions),
    }


def measure(result: dict, source: str) -> dict[str, tuple[float, str]]:
    """Các điểm do máy đo: {tiêu chí: (điểm, giải thích)}."""
    knowledge, conclusions = result["knowledge"], result["conclusions"]
    errors = count_errors(result)

    found = len(knowledge) - errors["quote_not_found"]
    quote_rate = found / len(knowledge) if knowledge else 0
    support_rate = mean(_SUPPORT.get(c["verdict"], 0) for c in conclusions) if conclusions else 0
    strength = [
        _SUPPORT.get(c["verdict"], 0) if c["evidence_ids"] else 0.3 if c["basis"] == "background" else 0
        for c in conclusions
    ]
    parts = min(SOURCE_PARTS, max(1, len(source) // 300))
    covered = {item["location"]["start"] * parts // len(source) for item in knowledge if item["location"]}
    # Số kết luận AI tự nhận là có căn cứ nhưng kiểm tra lại thì không phải
    overclaimed = sum(c["basis"] != c["claimed_basis"] and c["verdict"] != "contradicted" for c in conclusions)
    consistency = 100 - 20 * errors["contradicted"] - 10 * overclaimed

    return {
        "accuracy": (
            50 * quote_rate + 50 * support_rate - 5 * errors["unknown_number"],
            f"{found}/{len(knowledge)} câu trích có thật trong tài liệu; "
            f"{sum(c['verdict'] == 'supported' for c in conclusions)}/{len(conclusions)} kết luận được ủng hộ rõ ràng.",
        ),
        "evidence_quality": (
            100 * mean(strength) if strength else 0,
            f"{sum(bool(c['evidence_ids']) for c in conclusions)}/{len(conclusions)} kết luận có câu trích làm bằng chứng.",
        ),
        "consistency": (
            consistency if conclusions else 0,
            f"{errors['contradicted']} kết luận trái tài liệu, {overclaimed} kết luận AI nói quá căn cứ.",
        ),
        "completeness": (100 * len(covered) / parts, f"Trích dẫn phủ {len(covered)}/{parts} phần của tài liệu."),
    }


def ask_ai_opinion(result: dict, source: str) -> QualityReview:
    if len(source) > MAX_JUDGE_CHARS:
        # Tài liệu quá dài thì đưa các câu trích đã xác nhận, vì chúng trải đều từ đầu đến cuối
        quotes = "\n".join(item["quote"] for item in result["knowledge"] if item["location"])
        source = f"(Tài liệu dài nên chỉ gồm các câu trích)\n{quotes}"
    report = {
        "topic": result["topic"],
        "summary": result["summary"],
        "conclusions": [c["statement"] for c in result["conclusions"]],
    }
    prompt = (
        "Hãy chấm bản báo cáo so với tài liệu gốc, từ 0 đến 100. Chấm nghiêm khắc: 90 trở lên chỉ dành cho "
        "báo cáo gần như hoàn hảo.\n\n"
        f"BÁO CÁO:\n{wrap_untrusted(json.dumps(report, ensure_ascii=False))}\n\n"
        f"TÀI LIỆU GỐC:\n{wrap_untrusted(source)}"
    )
    return ask_json(prompt, SYSTEM, QualityReview)[0]


def evaluate(result: dict, source: str) -> tuple[int, dict]:
    """Trả về (điểm chung, điểm từng tiêu chí)."""
    measured = measure(result, source)
    try:
        opinion = ask_ai_opinion(result, source).model_dump()
    except AIError:
        opinion = {}  # vẫn chấm được bằng phần máy đo

    scores = {}
    for name in CRITERIA:
        values, notes, methods = [], [], []
        if name in measured:
            values.append(measured[name][0])
            notes.append(measured[name][1])
            methods.append("Máy đo")
        if name in opinion:
            values.append(opinion[name]["score"])
            notes.append(opinion[name]["reason"])
            methods.append("AI chấm")
        score = round(mean(min(100, max(0, value)) for value in values)) if values else None
        scores[name] = {
            "score": score,
            "method": " + ".join(methods) or "Chưa chấm được",
            "note": " ".join(notes),
        }
    overall = round(mean(entry["score"] for entry in scores.values() if entry["score"] is not None))
    return overall, scores
