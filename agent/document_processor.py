"""Làm sạch văn bản, chia tài liệu dài thành đoạn và tìm lại vị trí của câu trích dẫn."""

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # vị trí ký tự trong tài liệu
    end: int
    section: str
    text: str


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = "".join(char for char in text if char in "\n\t" or unicodedata.category(char) != "Cc")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _sections(text):
    """Danh sách (vị trí, tiêu đề) của các dòng tiêu đề dạng '# Tiêu đề'."""
    return [(match.start(), match.group(1).strip()) for match in re.finditer(r"^#{1,6} +(.+)$", text, re.M)]


def _section_at(sections, position):
    index = bisect_right([start for start, _ in sections], position) - 1
    return sections[index][1] if index >= 0 else ""


def split(text: str, limit: int) -> list[Chunk]:
    """Chia theo dòng, giữ thứ tự. Nối text các đoạn lại đúng bằng tài liệu ban đầu."""
    pieces = [line[i : i + limit] for line in text.splitlines(keepends=True) for i in range(0, len(line), limit)]
    sections = _sections(text)
    chunks, buffer, start = [], "", 0
    for piece in [*pieces, None]:
        if buffer and (piece is None or len(buffer) + len(piece) > limit):
            end = start + len(buffer)
            chunks.append(Chunk(len(chunks), start, end, _section_at(sections, start), buffer))
            buffer, start = "", end
        buffer += piece or ""
    return chunks


def outline(chunks: list[Chunk], limit: int) -> str:
    """Bản rút gọn của tài liệu dài: phần đầu của mỗi đoạn, kèm các tiêu đề."""
    share = limit // len(chunks)
    parts = []
    for chunk in chunks:
        headings = [title for _, title in _sections(chunk.text)]
        parts.append(chunk.text[: share // 2] + ("\n[Các mục: " + "; ".join(headings) + "]" if headings else ""))
    return "\n...\n".join(parts)[:limit]


class QuoteFinder:
    """Tìm câu trích dẫn trong tài liệu, bỏ qua khác biệt về hoa thường, khoảng trắng và dấu câu."""

    MIN_LENGTH = 4

    def __init__(self, text: str):
        self._text = text
        self._key, self._positions = self._simplify(text)
        self._sections = _sections(text)
        self._paragraphs = [match.start() for match in re.finditer(r"^.*\S.*$", text, re.M)]

    @staticmethod
    def _simplify(text):
        key, positions = [], []
        for i, char in enumerate(text):
            # Giữ dấu chấm, phẩy nằm giữa hai chữ số để 3.5 không bị coi là 35
            decimal = char in ".," and text[i - 1 : i].isdigit() and text[i + 1 : i + 2].isdigit()
            if char.isalnum() or decimal:
                for folded in char.casefold():
                    key.append(folded)
                    positions.append(i)
        return "".join(key), positions

    def find(self, quote: str) -> dict | None:
        """Trả về vị trí của câu trích, hoặc None nếu tài liệu không có câu đó."""
        start = end = None
        cursor = 0
        # AI đôi khi rút gọn câu trích bằng dấu ba chấm: mọi phần đều phải có, đúng thứ tự
        for part in re.split(r"\.{3}|…", unicodedata.normalize("NFC", quote)):
            key, _ = self._simplify(part)
            if not key:
                continue
            found = self._key.find(key, cursor)
            if len(key) < self.MIN_LENGTH or found < 0:
                return None
            cursor = found + len(key)
            start = self._positions[found] if start is None else start
            end = self._positions[cursor - 1] + 1
        if start is None:
            return None
        return {
            "start": start,
            "end": end,
            "section": _section_at(self._sections, start),
            "paragraph": bisect_right(self._paragraphs, start),
        }


def numbers_in(text: str) -> set[str]:
    return {number.replace(",", ".") for number in re.findall(r"\d+(?:[.,]\d+)*", text)}
