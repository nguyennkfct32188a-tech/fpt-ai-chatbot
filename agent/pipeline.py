"""Các bước của một lần nghiên cứu, không đụng tới ổ đĩa. Bản trên máy và bản trên mạng dùng chung file này."""

from datetime import datetime, timedelta, timezone

import config
import evaluation_engine
import evidence_checker
import reasoning_engine
from document_processor import QuoteFinder, split
from schemas import CRITERIA
from security import has_injection

VIETNAM_TIME = timezone(timedelta(hours=7))
BASIS_LABELS = {
    "document": "A. Trực tiếp từ tài liệu",
    "background": "B. Kiến thức nền của AI",
    "inference": "C. Suy luận của AI",
    "unverified": "D. Chưa xác minh",
}
VERDICT_LABELS = {
    "supported": "Có bằng chứng",
    "partial": "Bằng chứng một phần",
    "contradicted": "Trái với tài liệu",
    "unverified": "Chưa đủ bằng chứng",
}
INJECTION_WARNING = (
    "Tài liệu có câu giống như đang ra lệnh cho AI. AI được dặn không làm theo, nhưng bạn nên đọc kỹ kết quả."
)


def study(content: str, mode: str, progress) -> tuple[dict, str, tuple[int, dict] | None]:
    """Nghiên cứu một tài liệu, trả về (kết quả, tên model, điểm). Chỉ chế độ "full" mới có điểm.

    progress(tên_bước, phần_trăm) được gọi trước mỗi bước để báo tiến độ.
    """
    chunks = split(content, config.ENGINE.chunk_chars)
    evaluation = None
    if mode == "summary":
        result, model = _summarize(chunks, progress)
    else:
        result, model = _analyze(content, chunks, mode, progress)
        if mode == "full":
            progress("Bước 5/5: Chấm điểm và viết báo cáo", 85)
            evaluation = evaluation_engine.evaluate(result, content)
    result["warnings"] = [INJECTION_WARNING] if has_injection(content) else []
    return result, model, evaluation


def _summarize(chunks, progress):
    def on_chunk(done, total):
        progress(f"Đang tóm tắt ({done}/{total})", 10 + 80 * done // total)

    summary, model = reasoning_engine.summarize(chunks, on_chunk)
    return summary.model_dump(), model


def _analyze(content, chunks, mode, progress):
    progress("Bước 1/5: Hiểu tài liệu", 10)
    understanding, model = reasoning_engine.understand(chunks)
    result = understanding.model_dump()

    progress("Bước 2/5: Trích kiến thức", 20)
    knowledge = reasoning_engine.extract(
        chunks, lambda done, total: progress(f"Bước 2/5: Trích kiến thức ({done}/{total})", 20 + 30 * done // total)
    )
    result["knowledge"] = evidence_checker.verify_quotes(knowledge, QuoteFinder(content))
    if mode == "concepts":
        return result, model

    progress("Bước 3/5: Phân tích và lập luận", 55)
    reasoning = reasoning_engine.reason(understanding.model_dump(), result["knowledge"])

    progress("Bước 4/5: Kiểm chứng bằng chứng", 70)
    evidence = evidence_checker.review(reasoning.conclusions, result["knowledge"])
    result |= {
        **reasoning.model_dump(include={"summary", "analysis", "limitations", "to_verify"}),
        "conclusions": evidence_checker.judge(reasoning.conclusions, result["knowledge"], evidence, content),
        "contradictions": evidence.contradictions,
    }
    result["errors"] = evaluation_engine.count_errors(result)
    return result, model


def to_markdown(research: dict) -> str:
    """Báo cáo để sao chép hoặc tải về."""
    result = research["result"]
    created = datetime.fromisoformat(research["created_at"]).astimezone(VIETNAM_TIME)

    def section(title, lines):
        return [f"## {title}", "", *(lines or ["Không có."]), ""]

    def bullets(values):
        return [f"- {value}" for value in values]

    lines = [f"# Báo cáo nghiên cứu: {research['title']}", ""]
    lines += section(
        "Thông tin chung",
        bullets(
            [
                f"Mã nghiên cứu: {research['id']}",
                f"Tên tài liệu: {research['title']}",
                f"Nguồn: {research['url'] or 'Người dùng tự dán'}",
                f"Thời gian: {created:%d/%m/%Y %H:%M}",
                f"Model AI: {research['model']}",
            ]
        ),
    )
    lines += section("Chủ đề", [result["topic"]])
    if "objective" in result:
        lines += section("Mục tiêu", [result["objective"]])
    if "summary" in result:
        lines += section("Tóm tắt", [result["summary"]])
    if "key_points" in result:
        lines += section("Ý chính", bullets(result["key_points"]))
    if "analysis" in result:
        lines += section("Phân tích", bullets(f"**{p['question']}** {p['finding']}" for p in result["analysis"]))
    if "main_concepts" in result:
        lines += section("Khái niệm chính", bullets(result["main_concepts"]))
    if "knowledge" in result:
        lines += section("Bằng chứng từ tài liệu", bullets(_evidence_line(item) for item in result["knowledge"]))
    if "conclusions" in result:
        lines += section("Kết luận", bullets(_conclusion_line(c) for c in result["conclusions"]))
        lines += section("Chỗ tài liệu tự mâu thuẫn", bullets(result["contradictions"]))
        lines += section("Hạn chế", bullets(result["limitations"]))
        lines += section("Những điểm cần kiểm chứng", bullets(result["to_verify"]))
        lines += section("Đánh giá chất lượng (ước lượng)", _quality_lines(research["evaluations"]))
    if result["warnings"]:
        lines += section("Cảnh báo", bullets(result["warnings"]))
    return "\n".join(lines)


def _evidence_line(item):
    if not item["location"]:
        return f"[{item['id']}] {item['statement']} (không tìm thấy câu trích trong tài liệu)"
    place = f"đoạn {item['location']['paragraph']}"
    if item["location"]["section"]:
        place = f"mục \"{item['location']['section']}\", {place}"
    return f"[{item['id']}] {item['statement']} Trích: \"{item['quote']}\" ({place})"


def _conclusion_line(conclusion):
    evidence = ", ".join(f"[{i}]" for i in conclusion["evidence_ids"]) or "không có"
    return (
        f"**{conclusion['statement']}** {conclusion['explanation']} "
        f"({BASIS_LABELS[conclusion['basis']]}; {VERDICT_LABELS[conclusion['verdict']]}; bằng chứng: {evidence})"
    )


def _quality_lines(evaluations):
    lines = []
    for source, label in (("auto", "Máy và AI chấm"), ("human", "Người chấm")):
        if source not in evaluations:
            continue
        evaluation = evaluations[source]
        details = ", ".join(f"{CRITERIA[name]} {entry['score']}" for name, entry in evaluation["scores"].items())
        lines.append(f"- {label}: {evaluation['overall']:.0f}/100 ({details})")
    if lines:
        lines += ["", "Đây là điểm ước lượng, không phải xác suất câu trả lời đúng."]
    return lines
