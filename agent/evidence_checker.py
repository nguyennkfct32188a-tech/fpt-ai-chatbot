"""Kiểm chứng: câu trích dẫn có thật trong tài liệu không, kết luận có bằng chứng không."""

import json

from ai_engine import ask_json
from document_processor import QuoteFinder, numbers_in
from reasoning_engine import SYSTEM
from schemas import Conclusion, EvidenceReview
from security import wrap_untrusted


def verify_quotes(knowledge: list[dict], finder: QuoteFinder) -> list[dict]:
    """Máy tự dò từng câu trích trong tài liệu, không tin lời AI."""
    return [{**item, "location": finder.find(item["quote"])} for item in knowledge]


def review(conclusions: list[Conclusion], knowledge: list[dict]) -> EvidenceReview:
    """Nhờ AI soát lại (một lượt riêng) xem bằng chứng có thật sự ủng hộ kết luận không."""
    by_id = {item["id"]: item for item in knowledge}
    claims = [
        {
            "conclusion_id": number,
            "statement": conclusion.statement,
            "evidence": [by_id[i]["quote"] for i in conclusion.evidence_ids if i in by_id and by_id[i]["location"]],
        }
        for number, conclusion in enumerate(conclusions, start=1)
    ]
    quotes = [item["quote"] for item in knowledge if item["location"]]
    prompt = (
        "Bạn là người kiểm chứng khó tính. Với mỗi kết luận, so với bằng chứng của nó rồi xếp loại: "
        "supported (bằng chứng ủng hộ rõ ràng), partial (chỉ ủng hộ một phần), "
        "contradicted (bằng chứng hoặc tài liệu nói ngược lại), unverified (không đủ bằng chứng). "
        "Sau đó liệt kê những chỗ tài liệu tự mâu thuẫn với nhau.\n\n"
        + wrap_untrusted(json.dumps({"conclusions": claims, "document_quotes": quotes}, ensure_ascii=False))
    )
    return ask_json(prompt, SYSTEM, EvidenceReview)[0]


def judge(conclusions: list[Conclusion], knowledge: list[dict], evidence: EvidenceReview, source: str) -> list[dict]:
    """Gộp ý kiến AI với các quy tắc cứng. Quy tắc cứng luôn thắng."""
    by_id = {item["id"]: item for item in knowledge}
    verdicts = {verdict.conclusion_id: verdict for verdict in evidence.verdicts}
    source_numbers = numbers_in(source)

    judged = []
    for number, conclusion in enumerate(conclusions, start=1):
        evidence_ids = sorted({i for i in conclusion.evidence_ids if i in by_id and by_id[i]["location"]})
        opinion = verdicts.get(number)
        verdict = opinion.verdict if opinion else "unverified"
        note = opinion.reason if opinion else "AI chưa kiểm chứng kết luận này."
        basis = conclusion.basis

        unknown_numbers = []
        if basis == "document":
            unknown_numbers = sorted(numbers_in(conclusion.statement) - source_numbers)
        if basis in ("document", "inference") and not evidence_ids:
            basis, verdict = "unverified", "unverified"
            note = "Không tìm thấy câu trích nào trong tài liệu làm bằng chứng."
        elif verdict == "contradicted":
            basis = "unverified"
        elif unknown_numbers:
            basis, verdict = "unverified", "unverified"
            note = f"Con số không có trong tài liệu: {', '.join(unknown_numbers)}."
        elif basis == "background" and not evidence_ids and verdict == "supported":
            verdict = "unverified"  # kiến thức nền không có trong tài liệu nên không xác minh được

        judged.append(
            {
                "id": number,
                "statement": conclusion.statement,
                "explanation": conclusion.explanation,
                "basis": basis,
                "claimed_basis": conclusion.basis,
                "verdict": verdict,
                "note": note,
                "evidence_ids": evidence_ids,
                "unknown_numbers": unknown_numbers,
            }
        )
    return judged
