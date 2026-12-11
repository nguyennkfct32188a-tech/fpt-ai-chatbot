"""Khuôn dữ liệu: yêu cầu gửi lên API và câu trả lời mong muốn từ AI."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

import config

Text = Annotated[str, StringConstraints(strip_whitespace=True)]
Score = Annotated[int, Field(ge=0, le=100)]

CRITERIA = {
    "accuracy": "Độ chính xác",
    "completeness": "Độ đầy đủ",
    "relevance": "Độ liên quan",
    "evidence_quality": "Chất lượng bằng chứng",
    "consistency": "Tính nhất quán",
    "clarity": "Độ rõ ràng",
}


# ---- Yêu cầu gửi lên API ----
class DocumentRequest(BaseModel):
    title: Annotated[Text, Field(max_length=300)] = ""
    url: Annotated[Text, Field(max_length=2000)] = ""
    content: Annotated[Text, Field(max_length=config.MAX_CONTENT_CHARS)]


class AnalyzeRequest(DocumentRequest):
    mode: Literal["full", "concepts"] = "full"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[Text, Field(max_length=20_000)]


class ChatRequest(BaseModel):
    question: Annotated[Text, Field(min_length=1, max_length=4000)]
    history: Annotated[list[ChatMessage], Field(max_length=20)] = []
    url: Annotated[Text, Field(max_length=2000)] = ""
    content: Annotated[Text, Field(max_length=config.MAX_CONTENT_CHARS)] = ""  # bài học đang mở


class HumanScores(BaseModel):
    accuracy: Score
    completeness: Score
    relevance: Score
    evidence_quality: Score
    consistency: Score
    clarity: Score


class EvaluateRequest(BaseModel):
    research_id: str
    human_scores: HumanScores | None = None  # có thì lưu điểm người chấm, không có thì chạy chấm tự động


# ---- Câu trả lời của AI ----
class Understanding(BaseModel):
    topic: str = Field(description="Chủ đề chính, một câu ngắn")
    field: str = Field(description="Lĩnh vực, ví dụ: Sinh học")
    document_type: str = Field(description="Loại tài liệu, ví dụ: bài giảng, đề bài, bài báo")
    objective: str = Field(description="Mục tiêu của tài liệu")
    main_concepts: list[str] = Field(description="Tối đa 8 khái niệm quan trọng, chỉ ghi tên")


class KnowledgeItem(BaseModel):
    kind: Literal["concept", "definition", "fact", "rule", "formula", "relation", "note"]
    statement: str = Field(description="Kiến thức, viết gọn bằng tiếng Việt")
    quote: str = Field(description="Câu chép NGUYÊN VĂN từ tài liệu làm bằng chứng, tối đa 200 ký tự")


class Extraction(BaseModel):
    items: list[KnowledgeItem] = Field(description="Tối đa 12 mục quan trọng nhất")


class AnalysisPoint(BaseModel):
    question: str = Field(description="Một vấn đề nhỏ cần làm rõ")
    finding: str = Field(description="Phân tích ngắn gọn dựa trên dữ kiện")


class Conclusion(BaseModel):
    statement: str
    explanation: str = Field(description="Giải thích ngắn: dữ kiện nào dẫn đến kết luận này")
    basis: Literal["document", "background", "inference", "unverified"] = Field(
        description="document: ghi thẳng trong tài liệu; background: kiến thức nền của bạn; "
        "inference: bạn suy luận ra; unverified: chưa xác minh được"
    )
    evidence_ids: list[int] = Field(description="Số thứ tự các mục kiến thức làm bằng chứng")


class Reasoning(BaseModel):
    summary: str = Field(description="Tóm tắt 3-6 câu")
    analysis: list[AnalysisPoint] = Field(description="2-5 vấn đề nhỏ")
    conclusions: list[Conclusion] = Field(description="2-6 kết luận quan trọng")
    limitations: list[str] = Field(description="Tài liệu còn thiếu thông tin gì")
    to_verify: list[str] = Field(description="Những điểm người đọc nên kiểm chứng thêm")


class Verdict(BaseModel):
    conclusion_id: int
    verdict: Literal["supported", "partial", "contradicted", "unverified"]
    reason: str = Field(description="Lý do, một câu ngắn")


class EvidenceReview(BaseModel):
    verdicts: list[Verdict]
    contradictions: list[str] = Field(description="Những chỗ tài liệu tự mâu thuẫn, để trống nếu không có")


class Summary(BaseModel):
    topic: str = Field(description="Chủ đề chính, một câu ngắn")
    summary: str = Field(description="Tóm tắt 3-6 câu")
    key_points: list[str] = Field(description="3-8 ý chính")


class CriterionScore(BaseModel):
    score: int = Field(description="0 đến 100")
    reason: str = Field(description="Lý do, một câu ngắn")


class QualityReview(BaseModel):
    completeness: CriterionScore = Field(description="Báo cáo có bỏ sót ý quan trọng của tài liệu không")
    relevance: CriterionScore = Field(description="Báo cáo có bám sát chủ đề tài liệu không")
    clarity: CriterionScore = Field(description="Báo cáo có dễ hiểu không")


class BenchmarkAnswer(BaseModel):
    enough_information: bool = Field(description="Tài liệu có đủ thông tin để trả lời không")
    answer: str = Field(description="Câu trả lời ngắn gọn")
