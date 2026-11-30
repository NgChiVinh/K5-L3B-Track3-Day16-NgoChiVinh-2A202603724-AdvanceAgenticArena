"""Tiện ích dùng chung cho `critic` và `citation_checker`.

Mọi phép so khớp ở đây dùng CÙNG phép chuẩn hoá với `arena/scorer.py`
(NFC + casefold + gộp khoảng trắng) và CÙNG phạm vi MỘT DÒNG. Nhờ vậy
layer giữ lại đúng những claim scorer sẽ công nhận — kể cả khi mô hình
thật viết khác hoa/thường hay khoảng trắng — và không bao giờ phải sửa
`claim["text"]` (chỉ so khớp trên bản chuẩn hoá, chữ gốc giữ nguyên).
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")

#: Ký tự "bọc ngoài" mà mô hình thật hay thêm quanh một trích dẫn
#: (in đậm, nháy, dấu câu cuối). Chỉ được CẮT ở hai đầu — vẫn là substring.
EDGE_JUNK = " \t\r\n*_`\"'“”‘’«».,;:!?-–—•"


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def doc_lines(doc) -> list[str]:
    return [n for n in (norm(raw) for raw in (doc.body or "").splitlines()) if n]


def on_one_line(doc, normalised_text: str) -> bool:
    """`normalised_text` nằm nguyên văn trong MỘT dòng của `doc`."""
    return bool(normalised_text) and any(normalised_text in line for line in doc_lines(doc))


def seen_doc(doc, observed_raw: str) -> bool:
    """Lượt chạy đã thực sự nhìn thấy tài liệu này chưa?

    Được tính là đã thấy khi `doc_id` có trong một kết quả search (JSON)
    hoặc body về nguyên vẹn từ một lần fetch sạch. Trùng với cách scorer
    dựng tập `retrieved` (fetch + kết quả search), nên gắn vào tài liệu
    này không bị chấm `UNRETRIEVED`.
    """
    return f'"{doc.doc_id}"' in observed_raw or (bool(doc.body) and doc.body in observed_raw)


def find_source(ctx, normalised_text: str, observed_raw: str, prefer=None):
    """Tài liệu ĐÃ THẤY có một dòng chứa nguyên văn câu này, hoặc None.

    Ưu tiên `prefer` (doc_id hiện tại) nếu nó hợp lệ, rồi tới tài liệu
    đã fetch nguyên vẹn, rồi tới tài liệu chỉ xuất hiện trong search.
    """
    corpus = getattr(ctx, "corpus", None)
    if corpus is None or not normalised_text:
        return None
    if prefer:
        doc = corpus.get(prefer)
        if doc is not None and seen_doc(doc, observed_raw) and on_one_line(doc, normalised_text):
            return doc
    fallback = None
    for doc in corpus.docs:
        if not on_one_line(doc, normalised_text) or not seen_doc(doc, observed_raw):
            continue
        if doc.body and doc.body in observed_raw:
            return doc
        fallback = fallback or doc
    return fallback
