"""检查模板 docx 段落 55-125 的详细内容。"""
import sys
from docx import Document
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

p = Path(__file__).resolve().parent.parent / "毕业设计格式最终版.docx"
doc = Document(str(p))
for i in range(55, min(130, len(doc.paragraphs))):
    para = doc.paragraphs[i]
    t = (para.text or "").replace("\n", "↵")
    if len(t) > 100:
        t = t[:100] + "..."
    print(f"{i:3} [{para.style.name:12}] {t!r}")
