"""
将项目毕业论文 Markdown 转为 Word（.docx），样式继承自「毕业设计格式最终版.docx」。

交叉引用（书签 + 内部超链接）：
- 图题、表题（单行 **图M-N …** / **表 M-N …**，且标题行不含「分析」）自动插入书签 fig_M_N / tab_M_N。
- 「参考文献」节内以 [n] 开头的完整条目插入书签 ref_n。
- 正文自动将「图M-N」「表 M-N」及顺序引用「[n]」（非 Markdown 链接形式）转为指向上述书签的超链接。
- 亦可显式书写 Markdown 链接：[见图5-1](#fig-5-1)、[表6-1](#tab-6-1)、[文献1](#ref-1)，锚点中的连字符会规范为书签名中的下划线。

用法（在项目根目录 TXJ 下）:
  .\\.venv_gui\\Scripts\\python.exe scripts\\md_to_word.py
  .\\.venv_gui\\Scripts\\python.exe scripts\\md_to_word.py --input 毕业论文_xxx.md --output 输出.docx
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


def _strip_math_delimiters(s: str) -> str:
    s = s.replace("\\(", "(").replace("\\)", ")")
    s = s.replace("\\[", "[").replace("\\]", "]")
    return s


def _normalize_anchor_to_bookmark(anchor: str) -> str:
    """#fig-5-1、fig-5-1 → fig_5_1（Word 书签名）。"""
    a = anchor.strip()
    if a.startswith("#"):
        a = a[1:]
    return a.replace("-", "_")


def _next_bid(counter: list[int]) -> int:
    counter[0] += 1
    return counter[0]


def _add_bookmark_to_paragraph(paragraph, name: str, bid: int) -> None:
    """在段落首尾插入 bookmarkStart / bookmarkEnd，包裹整段内容。"""
    p = paragraph._p
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bid))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bid))
    p.insert(0, start)
    p.append(end)


def _append_hyperlink_to_bookmark(
    paragraph, display: str, bookmark_name: str, *, bold: bool = False
) -> None:
    """插入指向文档内书签的 w:hyperlink（正文交叉引用）。"""
    h = OxmlElement("w:hyperlink")
    h.set(qn("w:anchor"), bookmark_name)
    h.set(qn("w:history"), "1")
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    if bold:
        rpr.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(color)
    rpr.append(u)
    new_run.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = display
    new_run.append(t)
    h.append(new_run)
    paragraph._p.append(h)


def _append_run(
    paragraph,
    text: str,
    *,
    bold: bool = False,
    code: bool = False,
) -> None:
    if not text:
        return
    r = paragraph.add_run(text)
    if bold:
        r.bold = True
    if code:
        r.font.name = "Courier New"
        try:
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
        except Exception:
            pass
        r.font.size = Pt(10.5)


# 正文自动链接：图编号、表编号、[n] 文献（排除已是 [n]( 的 Markdown 链接）
_AUTOLINK_PATTERN = re.compile(
    r"(?P<fig>图(?P<fa>\d+)-(?P<fb>\d+))"
    r"|(?P<tab>表\s*(?P<ta>\d+)\s*-\s*(?P<tb>\d+))"
    r"|(?P<cite>\[(?P<cn>\d+)\](?!\())"
)


def _is_figure_title_caption(para_text: str) -> bool:
    lines = [ln.strip() for ln in para_text.strip().split("\n") if ln.strip()]
    if len(lines) != 1:
        return False
    s = lines[0]
    if not re.match(r"^\*\*图\d+-\d+", s):
        return False
    return "分析" not in s


def _is_table_title_caption(para_text: str) -> bool:
    lines = [ln.strip() for ln in para_text.strip().split("\n") if ln.strip()]
    if len(lines) != 1:
        return False
    s = lines[0]
    if not re.match(r"^\*\*表\s*\d+\s*-\s*\d+", s):
        return False
    return "分析" not in s


def _looks_like_reference_entry(para_text: str) -> bool:
    """参考文献条目：行首 [n] 且篇幅足够，避免把正文短句误判为条目。"""
    s = para_text.strip()
    return bool(re.match(r"^\[\d+\]\s+.{15,}", s, re.DOTALL))


def _bookmark_for_figure_caption(para_text: str) -> str | None:
    if not _is_figure_title_caption(para_text):
        return None
    m = re.match(r"^\*\*图(\d+)-(\d+)", para_text.split("\n")[0].strip())
    return f"fig_{m.group(1)}_{m.group(2)}" if m else None


def _bookmark_for_table_caption(para_text: str) -> str | None:
    if not _is_table_title_caption(para_text):
        return None
    m = re.match(r"^\*\*表\s*(\d+)\s*-\s*(\d+)", para_text.split("\n")[0].strip())
    return f"tab_{m.group(1)}_{m.group(2)}" if m else None


def _bookmark_for_reference_entry(para_text: str, in_references: bool) -> str | None:
    if not in_references or not _looks_like_reference_entry(para_text):
        return None
    m = re.match(r"^\[(\d+)\]", para_text.strip())
    return f"ref_{m.group(1)}" if m else None


def _add_plain_with_autolinks(
    paragraph,
    text: str,
    *,
    bold: bool = False,
    autolink_fig_tab: bool = True,
    autolink_cite: bool = True,
) -> None:
    """普通文本段：可选自动链到 fig_*/tab_*/ref_* 书签。"""
    if not text:
        return
    pos = 0
    for m in _AUTOLINK_PATTERN.finditer(text):
        if m.start() > pos:
            _append_run(paragraph, text[pos : m.start()], bold=bold, code=False)
        linked = False
        if m.group("fig") and autolink_fig_tab:
            bmk = f"fig_{m.group('fa')}_{m.group('fb')}"
            _append_hyperlink_to_bookmark(paragraph, m.group("fig"), bmk, bold=bold)
            linked = True
        elif m.group("tab") and autolink_fig_tab:
            bmk = f"tab_{m.group('ta')}_{m.group('tb')}"
            _append_hyperlink_to_bookmark(paragraph, m.group("tab"), bmk, bold=bold)
            linked = True
        elif m.group("cite") and autolink_cite:
            bmk = f"ref_{m.group('cn')}"
            _append_hyperlink_to_bookmark(paragraph, m.group("cite"), bmk, bold=bold)
            linked = True
        if not linked:
            _append_run(paragraph, m.group(0), bold=bold, code=False)
        pos = m.end()
    if pos < len(text):
        _append_run(paragraph, text[pos:], bold=bold, code=False)


_TOKEN = re.compile(
    r"(?P<bold>\*\*.+?\*\*)|(?P<code>`[^`]+`)|"
    r"(?P<mdlink>\[(?P<linktext>[^\]]+)\]\(#(?P<anchor>[^)]+)\))"
)


def _add_mixed_runs(
    paragraph,
    para_text: str,
    *,
    autolink_fig_tab: bool = True,
    autolink_cite: bool = True,
) -> None:
    """支持 **粗体**、`行内代码`、[文字](#fig-1-1) 及图/表/[n] 自动超链接。"""
    text = _strip_math_delimiters(para_text)
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() > pos:
            _add_plain_with_autolinks(
                paragraph,
                text[pos : m.start()],
                bold=False,
                autolink_fig_tab=autolink_fig_tab,
                autolink_cite=autolink_cite,
            )
        if m.group("bold"):
            inner = m.group("bold")[2:-2]
            _add_plain_with_autolinks(
                paragraph,
                inner,
                bold=True,
                autolink_fig_tab=autolink_fig_tab,
                autolink_cite=autolink_cite,
            )
        elif m.group("code"):
            _append_run(paragraph, m.group("code")[1:-1], bold=False, code=True)
        elif m.group("mdlink"):
            bmk = _normalize_anchor_to_bookmark(m.group("anchor"))
            _append_hyperlink_to_bookmark(paragraph, m.group("linktext"), bmk, bold=False)
        pos = m.end()
    if pos < len(text):
        _add_plain_with_autolinks(
            paragraph,
            text[pos:],
            bold=False,
            autolink_fig_tab=autolink_fig_tab,
            autolink_cite=autolink_cite,
        )
def _is_table_separator(line: str) -> bool:
    line = line.strip()
    if not line.startswith("|"):
        return False
    return re.match(r"^\|?[\s\-:|]+\|?\s*$", line) is not None


def _parse_table_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _clear_document_body(doc: Document) -> None:
    """删除正文段落与表格，但保留末尾 `sectPr`，否则 `document.sections` 为空无法插入表格。"""
    body = doc.element.body
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        body.remove(child)


def _set_paragraph_center(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def convert_md_to_docx(md_path: Path, template_path: Path, out_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    lines = text.replace("\r\n", "\n").split("\n")

    doc = Document(str(template_path))
    _clear_document_body(doc)

    i = 0
    title_done = False
    in_references = False
    bid_counter: list[int] = [0]

    while i < len(lines):
        line = lines[i]

        # 跳过 ``` 围栏代码块（含 mermaid）；Word 中需另导出为图片插入
        if line.strip().startswith("```"):
            lang = line.strip()[3:].strip()
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                i += 1
            if i < len(lines):
                i += 1
            if lang == "mermaid":
                p = doc.add_paragraph(style="Normal")
                r = p.add_run(
                    "【排版说明】上图为 Mermaid 流程图/示意图源码，可用 Typora、VS Code（Mermaid 插件）或 "
                    "https://mermaid.live 导出 PNG/SVG，替换本段说明插入 Word。"
                )
                r.italic = True
            continue

        # 跳过开头的 YAML 式 --- 若存在
        if line.strip() == "---" and i == 0:
            i += 1
            continue

        # 一级标题 # （论文题目）
        if line.startswith("# ") and not title_done:
            p = doc.add_paragraph()
            _set_paragraph_center(p)
            t = line[2:].strip()
            r = p.add_run(t)
            r.bold = True
            title_done = True
            i += 1
            continue

        # ## 章标题
        if line.startswith("## "):
            t = line[3:].strip()
            t = _strip_math_delimiters(t)
            in_references = t == "参考文献"
            if t.lower() == "abstract":
                p = doc.add_paragraph("Abstract", style="Heading 1")
                _set_paragraph_center(p)
            else:
                p = doc.add_paragraph(t, style="Heading 1")
                _set_paragraph_center(p)
            i += 1
            continue

        # ### 节标题
        if line.startswith("### "):
            t = line[4:].strip()
            t = _strip_math_delimiters(t)
            doc.add_paragraph(t, style="Heading 2")
            i += 1
            continue

        # #### 若有
        if line.startswith("#### "):
            t = line[5:].strip()
            t = _strip_math_delimiters(t)
            p = doc.add_paragraph(style="Normal")
            r = p.add_run(t)
            r.bold = True
            i += 1
            continue

        # 表格
        if line.strip().startswith("|") and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
            header = _parse_table_row(line)
            i += 2  # 跳过分隔行
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_parse_table_row(lines[i]))
                i += 1
            n_cols = max(len(header), max((len(r) for r in rows), default=0))
            table = doc.add_table(rows=1 + len(rows), cols=n_cols)
            table.style = "Table Grid"
            hdr_cells = table.rows[0].cells
            for j, h in enumerate(header):
                if j < n_cols:
                    hdr_cells[j].text = h
            for ri, row in enumerate(rows):
                for j in range(n_cols):
                    cell_text = row[j] if j < len(row) else ""
                    table.rows[ri + 1].cells[j].text = cell_text
            doc.add_paragraph()
            continue

        # 水平线
        if line.strip() == "---":
            doc.add_paragraph()
            i += 1
            continue

        # 空行
        if not line.strip():
            i += 1
            continue

        # 普通段落（可能多行直到空行）
        buf = [line]
        i += 1
        while i < len(lines):
            nl = lines[i]
            if (
                not nl.strip()
                or nl.startswith("#")
                or nl.strip() == "---"
                or (nl.strip().startswith("|") and i + 1 < len(lines) and _is_table_separator(lines[i + 1]))
            ):
                break
            buf.append(nl)
            i += 1
        para_text = "\n".join(buf).strip()
        if not para_text:
            continue
        autolink_fig_tab = not (
            _is_figure_title_caption(para_text) or _is_table_title_caption(para_text)
        )
        autolink_cite = not (
            in_references and _looks_like_reference_entry(para_text)
        )
        p = doc.add_paragraph(style="Normal")
        _add_mixed_runs(
            p,
            para_text,
            autolink_fig_tab=autolink_fig_tab,
            autolink_cite=autolink_cite,
        )
        bm = (
            _bookmark_for_figure_caption(para_text)
            or _bookmark_for_table_caption(para_text)
            or _bookmark_for_reference_entry(para_text, in_references)
        )
        if bm:
            _add_bookmark_to_paragraph(p, bm, _next_bid(bid_counter))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"已生成: {out_path.resolve()}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Markdown 转 Word（使用学校模板样式）")
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "毕业论文_基于神经网络的货车车型识别系统.md",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=root / "毕业设计格式最终版.docx",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "毕业论文_基于神经网络的货车车型识别系统.docx",
    )
    args = parser.parse_args()

    if not args.template.is_file():
        print(f"找不到模板: {args.template}", file=sys.stderr)
        sys.exit(1)
    if not args.input.is_file():
        print(f"找不到 Markdown: {args.input}", file=sys.stderr)
        sys.exit(1)

    convert_md_to_docx(args.input, args.template, args.output)


if __name__ == "__main__":
    main()
