import html
import re
from pathlib import Path
import markdown as md_lib
from weasyprint import HTML
from graph import REQUIRED_DRAFT_HEADERS
FONTS_DIR = Path(__file__).parent / "fonts"
FONT_REGULAR = FONTS_DIR / "NotoSansHebrew-Regular.ttf"
FONT_BOLD = FONTS_DIR / "NotoSansHebrew-Bold.ttf"
ACCENT_COLOR = "#FF6600" 

def _safe_currency(text: str) -> str:
    return text.replace("₪", 'ש"ח')

_CENTERED_LINE_PATTERNS = [
    r"^\*\*בבית משפט לתביעות קטנות\*\*$",
    r'^\*\*ב[^*]+\*\*$',       
    r'^ת"ק.*$',
    r"^\*\*- נ ג ד -\*\*$",
    r"^\*\*כתב תביעה\*\*$",
]

_SECTION_HEADER_PATTERNS = [rf"^\*\*{re.escape(h)}\*\*$" for h in REQUIRED_DRAFT_HEADERS]

# Wrap centered/section-header lines in styled <div> tags for the PDF layout
def _wrap_special_lines(escaped_markdown: str) -> str:
    lines = escaped_markdown.split("\n")
    out = []
    for line in lines:
        stripped = line.strip()
        is_centered = any(re.match(p, stripped) for p in _CENTERED_LINE_PATTERNS)
        is_section_header = any(re.match(p, stripped) for p in _SECTION_HEADER_PATTERNS)
        if is_centered or is_section_header:
            inner = stripped
            if inner.startswith("**") and inner.endswith("**"):
                inner = inner[2:-2]
            css_class = "centered-line" if is_centered else "section-header"
            out.append(f'<div class="{css_class}"><strong>{inner}</strong></div>')
        else:
            out.append(line)
    return "\n".join(out)

# Build the full HTML document (with embedded fonts and CSS) from the draft markdown
def _build_html(draft_markdown: str) -> str:
    escaped = html.escape(draft_markdown, quote=False)
    escaped = _safe_currency(escaped)
    escaped = _wrap_special_lines(escaped)
    body_html = md_lib.markdown(escaped, extensions=["nl2br"])
    return f"""<!DOCTYPE html>
<html dir="rtl" lang="he">
<head>
<meta charset="utf-8">
<style>
@font-face {{
    font-family: "DocFont";
    src: url("file://{FONT_REGULAR}");
    font-weight: 400;
}}
@font-face {{
    font-family: "DocFont";
    src: url("file://{FONT_BOLD}");
    font-weight: 700;
}}
@page {{
    size: A4;
    margin: 2.2cm 2cm 2.3cm 2cm;
    @bottom-center {{
        content: counter(page) " מתוך " counter(pages);
        font-family: "DocFont";
        font-size: 9pt;
        color: #888888;
    }}
}}
body {{
    font-family: "DocFont", sans-serif;
    direction: rtl;
    text-align: right;
    font-size: 11.5pt;
    line-height: 1.7;
    color: #1a1a1a;
}}
p {{
    margin: 0 0 10pt 0;
    text-align: justify;
    text-align-last: right;
}}
ol {{
    margin: 0 0 10pt 0;
    padding-right: 1.4em;
    padding-left: 0;
}}
li {{
    margin-bottom: 8pt;
    text-align: justify;
    text-align-last: right;
}}
strong {{ font-weight: 700; }}
hr {{
    border: none;
    border-top: 1px solid #cccccc;
    margin: 16pt 0 8pt 0;
}}
.centered-line {{
    text-align: center;
    font-weight: 700;
    margin: 2pt 0;
}}
/* כותרות הסעיפים המחייבים (רקע עובדתי / עילת התביעה / הסעד המבוקש / רשימת
   נספחים) - קו הדגשה בצבע המותג, עקבי עם עיצוב האפליקציה ב-style.css */
.section-header {{
    font-size: 12.5pt;
    border-right: 3px solid {ACCENT_COLOR};
    padding-right: 8pt;
    margin: 18pt 0 8pt 0;
    text-align: right;
}}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""

# Render a claim draft (markdown) into downloadable PDF bytes
def draft_to_pdf_bytes(draft_markdown: str) -> bytes:
    html_doc = _build_html(draft_markdown)
    return HTML(string=html_doc, base_url=str(FONTS_DIR)).write_pdf()