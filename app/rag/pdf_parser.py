"""本地 PDF → Markdown 解析器。

MinerU 的 token 失效或网络不可用时，用它作为降级方案。
保险条款 PDF 都是文本型，且章节编号有规律，用规则还原标题层级即可，
不依赖大模型，速度快且不会被 max_tokens 截断。
"""

import re
from pathlib import Path

from pypdf import PdfReader

# 第X部分 / 第X条 / 1.1.1 / 1.1 / 1
RE_PART = re.compile(r"^第[一二三四五六七八九十百]+部分\s*[:：]?\s*(\S.{0,28})$")
RE_ARTICLE = re.compile(r"^第[一二三四五六七八九十百零]+条\s*[:：]?\s*(\S.{0,28})$")
RE_NUM3 = re.compile(r"^(\d+\.\d+\.\d+)\s*[、.．]?\s*(\S.{0,28})$")
RE_NUM2 = re.compile(r"^(\d+\.\d+)\s*[、.．]?\s*(\S.{0,28})$")
RE_NUM1 = re.compile(r"^(\d+)\s+(\S.{0,28})$")

MAX_TITLE_LEN = 30


def _is_title_text(text: str) -> bool:
    """标题不应过长，也不应以句读符号结尾"""
    if not text or len(text) > MAX_TITLE_LEN:
        return False
    return text[-1] not in "。；;，,：:、"


def pdf_to_markdown(path: str | Path) -> str:
    """把 PDF 转成带 # 标题的 Markdown"""
    reader = PdfReader(str(path))
    lines: list[str] = []

    for page in reader.pages:
        text = page.extract_text() or ""
        for raw in text.split("\n"):
            line = raw.replace("\u3000", " ").strip()
            if not line:
                continue
            # 丢掉孤立的页码行，如 "12"、"- 12 -"
            if re.fullmatch(r"[-—\s]*\d{1,3}[-—\s]*", line):
                continue
            lines.append(line)

    out: list[str] = []
    for line in lines:
        match = RE_PART.match(line)
        if match and _is_title_text(match.group(1)):
            out.append("# " + line)
            continue
        match = RE_ARTICLE.match(line)
        if match and _is_title_text(match.group(1)):
            out.append("## " + line)
            continue
        match = RE_NUM3.match(line)
        if match and _is_title_text(match.group(2)):
            out.append("### " + line)
            continue
        match = RE_NUM2.match(line)
        if match and _is_title_text(match.group(2)):
            out.append("## " + line)
            continue
        match = RE_NUM1.match(line)
        if match and _is_title_text(match.group(2)):
            out.append("# " + line)
            continue
        out.append(line)

    return "\n".join(out)
