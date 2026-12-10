"""
Script khởi tạo Báo cáo Đồ án Môn Xử lý Ảnh Số (docs/BaoCao_DoAn_XuLyAnhSo.docx)
Nguyên tắc: CLONE 100% FORMAT GỐC từ docs/baocaochoTruong/12_FinalProjectReport.docx
và chuẩn hóa toàn bộ định dạng học thuật Microsoft Word:
- Trang bìa & Trang danh sách thành viên nằm gọn đúng 1 trang/phần, không tràn trang trắng.
- Hệ thống đánh số tự động chuẩn Multilevel List (CHƯƠNG 1..7 -> 1.1, 2.1, 2.3.1...), tự sang trang đầu chương.
- Công thức toán học chuẩn Native Word Equation (OMML <m:oMathPara>) căn giữa + đánh số (2.1)-(2.3), ký hiệu inline có subscript/superscript.
- Khung Thuật toán 4.1 đóng hộp chuẩn IEEE, căn trái (không bị giãn chữ Justify), tiếng Việt có dấu đầy đủ.
- Bảng biểu căn chỉnh độ rộng cột tối ưu (không gãy từ EOSINOPHIL, CosineAnnealingLR), header lặp qua trang, không cắt đôi dòng.
- Hình ảnh gắn keep_with_next để không tách rời ảnh và chú thích; Caption gắn field SEQ chuẩn Word.
- Tự động đồng bộ MỤC LỤC, DANH MỤC HÌNH ẢNH, DANH MỤC BẢNG với số trang thực tế.
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


# =============================================================================
# CÁC HÀM HỖ TRỢ XML & ĐỊNH DẠNG WORD CHUẨN
# =============================================================================

def replace_para_text_keep_format(paragraph, new_text: str):
    """Thay đổi văn bản của paragraph nhưng giữ nguyên định dạng của run đầu tiên."""
    if paragraph.runs:
        paragraph.runs[0].text = new_text
        for r in paragraph.runs[1:]:
            r.text = ""
    else:
        paragraph.text = new_text


def set_keep_with_next(paragraph, val: bool = True):
    pPr = paragraph._p.get_or_add_pPr()
    existing = pPr.find(qn("w:keepNext"))
    if val and existing is None:
        pPr.append(OxmlElement("w:keepNext"))
    elif not val and existing is not None:
        pPr.remove(existing)


def set_page_break_before(paragraph, val: bool = True):
    pPr = paragraph._p.get_or_add_pPr()
    existing = pPr.find(qn("w:pageBreakBefore"))
    if val and existing is None:
        pPr.append(OxmlElement("w:pageBreakBefore"))
    elif not val and existing is not None:
        pPr.remove(existing)


def set_heading_numbering(paragraph, num_id: int = 12, ilvl: int = 0):
    """Gắn multilevel list numId=12, ilvl=0 để hiển thị 'CHƯƠNG X:' và đồng bộ mục con X.Y, X.Y.Z."""
    pPr = paragraph._p.get_or_add_pPr()
    old = pPr.find(qn("w:numPr"))
    if old is not None:
        pPr.remove(old)
    numPr = parse_xml(
        f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{ilvl}"/><w:numId w:val="{num_id}"/></w:numPr>'
    )
    pPr.append(numPr)


def add_bookmark(paragraph, bookmark_name: str, bm_id: int):
    """Bọc nội dung paragraph trong bookmark để Mục lục / Danh mục Hình & Bảng nhảy tới chính xác."""
    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bm_id))
    bm_start.set(qn("w:name"), bookmark_name)

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bm_id))

    p = paragraph._p
    pPr = p.find(qn("w:pPr"))
    if pPr is not None:
        pPr.addnext(bm_start)
    else:
        p.insert(0, bm_start)
    p.append(bm_end)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=70, bottom=70, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            f"</w:tcMar>"
        )
    )


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def enable_update_fields_on_open(doc):
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        settings.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))


# =============================================================================
# HỆ THỐNG GHI NHẬN MỤC LỤC / HÌNH / BẢNG ĐỂ ĐỒNG BỘ TỰ ĐỘNG
# =============================================================================

class ReportTracker:
    def __init__(self):
        self.bm_counter = 200
        self.chap_idx = 0
        self.h2_idx = 0
        self.h3_idx = 0
        self.fig_idx = 0
        self.tbl_idx = 0
        self.toc_entries = []  # (level, display_text, bm_name, search_key)
        self.fig_entries = []  # (label_part, desc_part, bm_name, search_key)
        self.tbl_entries = []  # (label_part, desc_part, bm_name, search_key)

    def next_bm_id(self) -> int:
        self.bm_counter += 1
        return self.bm_counter


# =============================================================================
# CÁC HÀM DỰNG VĂN BẢN, ĐỀ MỤC, DANH SÁCH, RICH-TEXT INLINE MATH
# =============================================================================

def add_rich_runs(paragraph, text: str):
    """
    Hỗ trợ đánh dấu toán học inline gọn đẹp ngay trong chuỗi văn bản:
    - _{*...} : chỉ số dưới in nghiêng
    - _{...}  : chỉ số dưới thường
    - ^{*...} : chỉ số trên in nghiêng
    - ^{...}  : chỉ số trên thường
    - *{...}  : chữ in nghiêng (italic)
    """
    token_re = re.compile(r"(_\{\*[^{}]+\}|_\{[^{}]+\}|\^\{\*[^{}]+\}|\^\{[^{}]+\}|\*\{[^{}]+\})")
    pos = 0
    for m in token_re.finditer(text):
        if m.start() > pos:
            paragraph.add_run(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("_{*"):
            r = paragraph.add_run(tok[3:-1])
            r.font.subscript = True
            r.italic = True
        elif tok.startswith("_{"):
            r = paragraph.add_run(tok[2:-1])
            r.font.subscript = True
        elif tok.startswith("^{*"):
            r = paragraph.add_run(tok[3:-1])
            r.font.superscript = True
            r.italic = True
        elif tok.startswith("^{"):
            r = paragraph.add_run(tok[2:-1])
            r.font.superscript = True
        elif tok.startswith("*{"):
            r = paragraph.add_run(tok[2:-1])
            r.italic = True
        pos = m.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def add_chapter_h1(doc, tracker: ReportTracker, title: str, page_break: bool = True):
    tracker.chap_idx += 1
    tracker.h2_idx = 0
    tracker.h3_idx = 0
    tracker.fig_idx = 0
    tracker.tbl_idx = 0

    p = doc.add_paragraph(title, style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_heading_numbering(p, num_id=12, ilvl=0)
    set_keep_with_next(p, True)
    if page_break:
        set_page_break_before(p, True)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_Ch_{tracker.chap_idx}"
    add_bookmark(p, bm_name, bm_id)
    tracker.toc_entries.append((1, f"CHƯƠNG {tracker.chap_idx}: {title}", bm_name, title))
    return p


def add_unnumbered_h1(doc, tracker: ReportTracker, title: str, page_break: bool = True):
    p = doc.add_paragraph(title, style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_keep_with_next(p, True)
    if page_break:
        set_page_break_before(p, True)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_Un_{bm_id}"
    add_bookmark(p, bm_name, bm_id)
    tracker.toc_entries.append((1, title, bm_name, title))
    return p


def add_h2(doc, tracker: ReportTracker, title: str):
    tracker.h2_idx += 1
    tracker.h3_idx = 0
    p = doc.add_paragraph(title, style="Heading 2")
    set_keep_with_next(p, True)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_H2_{tracker.chap_idx}_{tracker.h2_idx}"
    add_bookmark(p, bm_name, bm_id)
    num_str = f"{tracker.chap_idx}.{tracker.h2_idx}"
    tracker.toc_entries.append((2, f"{num_str} {title}", bm_name, f"{num_str} {title[:28]}"))
    return p


def add_h3(doc, tracker: ReportTracker, title: str):
    tracker.h3_idx += 1
    p = doc.add_paragraph(title, style="Heading 3")
    set_keep_with_next(p, True)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_H3_{tracker.chap_idx}_{tracker.h2_idx}_{tracker.h3_idx}"
    add_bookmark(p, bm_name, bm_id)
    num_str = f"{tracker.chap_idx}.{tracker.h2_idx}.{tracker.h3_idx}"
    tracker.toc_entries.append((3, f"{num_str} {title}", bm_name, f"{num_str} {title[:28]}"))
    return p


def add_body(doc, text: str, first_line_indent: float = 0.42):
    p = doc.add_paragraph(style="Normal")
    if first_line_indent > 0:
        p.paragraph_format.first_line_indent = Inches(first_line_indent)
    add_rich_runs(p, text)
    return p


def add_bullet(doc, lead_bold: str, rest: str):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.left_indent = Inches(0.38)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(4)
    r_bullet = p.add_run("•  ")
    r_bullet.bold = True
    r_prefix = p.add_run(lead_bold)
    r_prefix.bold = True
    add_rich_runs(p, rest)
    return p


def add_where_item(doc, symbol_rich: str, explanation_rich: str):
    """Dòng giải thích ký hiệu 'Trong đó:' dưới công thức toán, căn chỉnh gọn đẹp."""
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.left_indent = Inches(0.45)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(2)
    p.add_run("–  ")
    add_rich_runs(p, symbol_rich)
    p.add_run(": ")
    add_rich_runs(p, explanation_rich)
    return p


# =============================================================================
# CÔNG THỨC TOÁN HỌC NATIVE WORD OMML (<m:oMath>) & KHUNG THUẬT TOÁN
# =============================================================================

def _m_r(text: str, italic: bool = True) -> str:
    sty = "" if italic else '<m:sty m:val="p"/>'
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        f"<m:r>"
        f'<m:rPr>{sty}</m:rPr>'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/><w:sz w:val="25"/></w:rPr>'
        f'<m:t xml:space="preserve">{escaped}</m:t>'
        f"</m:r>"
    )


def add_equation_row(doc, omath_inner_xml: str, eq_number: str):
    """
    Định dạng công thức toán học OMML chuẩn IEEE / Microsoft Word:
    Dùng Tab căn giữa trang (4530 dxa) cho <m:oMath> và Tab căn phải sát lề (9061 dxa) cho số thứ tự (2.x),
    hiển thị đầy đủ 100% không bao giờ bị cắt khung trên cả Microsoft Word lẫn LibreOffice.
    """
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.25
    p._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:tabs {nsdecls("w")}>'
            '<w:tab w:val="center" w:pos="4530"/>'
            '<w:tab w:val="right" w:pos="9061"/>'
            "</w:tabs>"
        )
    )
    p.add_run("\t")
    p._p.append(parse_xml(f'<m:oMath {nsdecls("m", "w")}>{omath_inner_xml}</m:oMath>'))
    r_num = p.add_run(f"\t({eq_number})")
    r_num.font.size = Pt(12.5)
    return p


def add_algorithm_box(doc, title_text: str, io_lines: list[tuple[str, str]], step_lines: list[str]):
    """
    Khung Mã giả Thuật toán chuẩn IEEE/LaTeX:
    - Hàng tiêu đề nền xanh nhạt #D9E2F3, chữ đậm.
    - Hàng nội dung nền #F8F9FA, mỗi bước là một paragraph căn trái độc lập (tuyệt đối không giãn chữ Justify!),
      tiếng Việt có dấu đầy đủ, ký hiệu toán học rõ ràng.
    """
    tbl = doc.add_table(rows=2, cols=1)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    col_w = Inches(6.25)
    for row in tbl.rows:
        set_row_cant_split(row)
        row.cells[0].width = col_w

    # Header cell
    c_head = tbl.rows[0].cells[0]
    set_cell_shading(c_head, "D9E2F3")
    set_cell_margins(c_head, top=90, bottom=90, left=150, right=150)
    p_h = c_head.paragraphs[0]
    p_h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_h.paragraph_format.space_before = Pt(1)
    p_h.paragraph_format.space_after = Pt(1)
    p_h.paragraph_format.line_spacing = 1.15
    rh = p_h.add_run(title_text)
    rh.bold = True
    rh.font.size = Pt(12)

    # Body cell
    c_body = tbl.rows[1].cells[0]
    set_cell_shading(c_body, "F8F9FA")
    set_cell_margins(c_body, top=100, bottom=100, left=160, right=150)

    first_p = True
    for label, desc in io_lines:
        p = c_body.paragraphs[0] if first_p else c_body.add_paragraph(style="Normal")
        first_p = False
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.2
        rl = p.add_run(label)
        rl.bold = True
        rl.font.size = Pt(11.5)
        add_rich_runs(p, desc)
        for r in p.runs[1:]:
            r.font.size = Pt(11.5)

    # Đường kẻ mảnh phân cách Input/Output và các bước
    p_sep = c_body.add_paragraph(style="Normal")
    p_sep.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_sep.paragraph_format.space_before = Pt(2)
    p_sep.paragraph_format.space_after = Pt(4)
    p_sep.paragraph_format.line_spacing = 1.0
    p_sep._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="1" w:color="BFBFBF"/></w:pBdr>'
        )
    )

    for step in step_lines:
        p = c_body.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        is_sub = step.startswith("   ")
        if is_sub:
            p.paragraph_format.left_indent = Inches(0.30)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            text_clean = step.strip()
        else:
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.first_line_indent = Inches(-0.18)
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2)
            text_clean = step

        p.paragraph_format.line_spacing = 1.2
        add_rich_runs(p, text_clean)
        for r in p.runs:
            r.font.size = Pt(11.5)
            if is_sub:
                r.font.name = "Consolas"
                r.font.size = Pt(10.5)

    p_after = doc.add_paragraph("", style="Normal")
    p_after.paragraph_format.space_before = Pt(0)
    p_after.paragraph_format.space_after = Pt(4)
    return tbl


def add_todo_box(doc, owner: str, tasks: list[str]):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_row_cant_split(tbl.rows[0])

    cell = tbl.rows[0].cells[0]
    cell.width = Inches(6.25)
    set_cell_shading(cell, "FFFDF5")
    set_cell_margins(cell, top=90, bottom=90, left=150, right=150)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    r1 = p.add_run(f"[Khung nội dung chờ bổ sung – {owner}]")
    r1.bold = True
    r1.font.size = Pt(12)
    r1.font.color.rgb = RGBColor(0x7F, 0x4F, 0x00)

    for item in tasks:
        p2 = cell.add_paragraph(style="Normal")
        p2.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p2.paragraph_format.left_indent = Inches(0.22)
        p2.paragraph_format.first_line_indent = Inches(-0.14)
        p2.paragraph_format.space_before = Pt(1.5)
        p2.paragraph_format.space_after = Pt(2.5)
        p2.paragraph_format.line_spacing = 1.2
        r = p2.add_run(f"• {item}")
        r.italic = True
        r.font.size = Pt(11.5)

    p_sp = doc.add_paragraph("", style="Normal")
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(4)


# =============================================================================
# HÌNH ẢNH & BẢNG BIỂU CHUẨN CAPTION ĐỘNG (STYLEREF + SEQ)
# =============================================================================

def _build_dynamic_caption_runs(p_cap, kind: str, chap_num: int, seq_num: int, desc_text: str):
    """
    Tạo Caption chuẩn Microsoft Word tương thích hoàn hảo với cả Word và LibreOffice:
    {kind} {chap_num}.<SEQ {kind} \\* ARABIC [\\r 1]>. {desc_text}
    - Vẫn là field SEQ {kind} thật nên Word Update Table of Figures (TOC \\c "Hình" / "Bảng") nhận 100%.
    - Dùng \\r 1 ở đầu mỗi chương thay cho STYLEREF 1 \\s để tránh lỗi LibreOffice chèn tên chương vào số hiệu bảng/hình.
    """
    reset_flag = " \\r 1" if seq_num == 1 else ""
    esc_desc = (
        desc_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    xml_runs = (
        f'<w:p xmlns:w="{W_NS}">'
        f'<w:r><w:t xml:space="preserve">{kind} {chap_num}.</w:t></w:r>'
        f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> SEQ {kind} \\* ARABIC{reset_flag} </w:instrText></w:r>'
        f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:t>{seq_num}</w:t></w:r>'
        f'<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        f'<w:r><w:t xml:space="preserve">. {esc_desc}</w:t></w:r>'
        f"</w:p>"
    )
    parsed = parse_xml(xml_runs)
    for child in list(parsed):
        p_cap._p.append(child)


def add_figure(doc, tracker: ReportTracker, img_path: Path, desc_text: str, width_inches: float = 5.75):
    if not img_path.exists():
        add_body(doc, f"[Thiếu file ảnh: {img_path.name}]")
        return

    tracker.fig_idx += 1
    p_img = doc.add_paragraph(style="Normal")
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Inches(0)
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    set_keep_with_next(p_img, True)  # Không bao giờ để ảnh ở trang trước mà chú thích rớt sang trang sau!
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph(style="Caption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)
    _build_dynamic_caption_runs(p_cap, "Hình", tracker.chap_idx, tracker.fig_idx, desc_text)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_Fig_{tracker.chap_idx}_{tracker.fig_idx}"
    add_bookmark(p_cap, bm_name, bm_id)

    label_part = f"Hình {tracker.chap_idx}.{tracker.fig_idx}."
    tracker.fig_entries.append((label_part, desc_text, bm_name, f"{label_part} {desc_text[:28]}"))


def add_styled_table(
    doc,
    tracker: ReportTracker,
    headers: list[str],
    rows: list[list[str]],
    desc_text: str,
    col_widths_inches: list[float],
    col_alignments: list[WD_ALIGN_PARAGRAPH],
    bold_last_row: bool = False,
):
    tracker.tbl_idx += 1
    p_cap = doc.add_paragraph(style="Caption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(10)
    p_cap.paragraph_format.space_after = Pt(4)
    set_keep_with_next(p_cap, True)  # Tiêu đề Bảng luôn đi liền với Bảng
    _build_dynamic_caption_runs(p_cap, "Bảng", tracker.chap_idx, tracker.tbl_idx, desc_text)

    bm_id = tracker.next_bm_id()
    bm_name = f"_Toc_Tbl_{tracker.chap_idx}_{tracker.tbl_idx}"
    add_bookmark(p_cap, bm_name, bm_id)
    label_part = f"Bảng {tracker.chap_idx}.{tracker.tbl_idx}."
    tracker.tbl_entries.append((label_part, desc_text, bm_name, f"{label_part} {desc_text[:28]}"))

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Thiết lập đồng bộ w:tblGrid theo đúng col_widths_inches để Word & LibreOffice không chia đều cột
    old_grid = tbl._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl._tbl.remove(old_grid)
    grid_cols_xml = "".join(f'<w:gridCol w:w="{int(round(w * 1440))}"/>' for w in col_widths_inches)
    tbl._tbl.tblPr.addnext(parse_xml(f'<w:tblGrid {nsdecls("w")}>{grid_cols_xml}</w:tblGrid>'))

    # Hàng tiêu đề
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for col_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        cell.width = Inches(col_widths_inches[col_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "D9E2F3")
        set_cell_margins(cell, top=75, bottom=75, left=90, right=90)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(h_text)
        r.bold = True
        r.font.size = Pt(11.5)

    # Các hàng dữ liệu
    for r_idx, row_vals in enumerate(rows, start=1):
        row = tbl.rows[r_idx]
        set_row_cant_split(row)
        is_total_row = bold_last_row and (r_idx == len(rows))
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths_inches[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_total_row:
                set_cell_shading(cell, "F2F5FA")
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = col_alignments[c_idx]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.size = Pt(11.5)
            if is_total_row:
                r.bold = True

    p_after = doc.add_paragraph("", style="Normal")
    p_after.paragraph_format.space_before = Pt(0)
    p_after.paragraph_format.space_after = Pt(4)
    return tbl


def add_ieee_reference(doc, num: int, parts: list[tuple[str, bool]]):
    """
    Định dạng Tài liệu tham khảo chuẩn IEEE:
    - Căn trái (LEFT) để URL không bao giờ làm giãn khoảng trắng.
    - Hanging indent 0.42 inch để [1]..[15] thẳng cột đẹp mắt.
    - Hỗ trợ in nghiêng chuẩn tên Sách / Tạp chí / Hội nghị.
    """
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.42)
    p.paragraph_format.first_line_indent = Inches(-0.42)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25

    p.add_run(f"[{num}]\t")
    p._p.get_or_add_pPr().append(
        parse_xml(f'<w:tabs {nsdecls("w")}><w:tab w:val="left" w:pos="605"/></w:tabs>')
    )
    for txt, is_italic in parts:
        r = p.add_run(txt)
        r.italic = is_italic
        r.font.size = Pt(12.5)
    return p


# =============================================================================
# XÂY DỰNG XML CHO MỤC LỤC (TOC), DANH MỤC HÌNH ẢNH (TOF), DANH MỤC BẢNG (TOT)
# =============================================================================

def _make_toc_entry_p_xml(
    style_id: str,
    display_text: str,
    bm_name: str,
    page_str: str,
    include_begin_instr: str | None = None,
) -> etree._Element:
    esc_text = (
        display_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    begin_xml = ""
    if include_begin_instr is not None:
        begin_xml = (
            f'<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {include_begin_instr} </w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        )
    bold_xml = "<w:b/>" if style_id == "TOC1" else ""
    xml = (
        f'<w:p xmlns:w="{W_NS}">'
        f"<w:pPr>"
        f'<w:pStyle w:val="{style_id}"/>'
        f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9061"/></w:tabs>'
        f'<w:spacing w:before="40" w:after="40" w:line="276" w:lineRule="auto"/>'
        f"<w:rPr>{bold_xml}<w:noProof/><w:sz w:val=\"24\"/><w:szCs w:val=\"24\"/></w:rPr>"
        f"</w:pPr>"
        f"{begin_xml}"
        f'<w:hyperlink w:anchor="{bm_name}" w:history="1">'
        f"<w:r><w:rPr>{bold_xml}<w:noProof/><w:color w:val=\"000000\"/><w:sz w:val=\"24\"/><w:szCs w:val=\"24\"/></w:rPr>"
        f'<w:t xml:space="preserve">{esc_text}</w:t></w:r>'
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:tab/></w:r>'
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:instrText xml:space="preserve"> PAGEREF {bm_name} \\h </w:instrText></w:r>'
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
        f"<w:r><w:rPr>{bold_xml}<w:noProof/><w:color w:val=\"000000\"/><w:sz w:val=\"24\"/><w:szCs w:val=\"24\"/></w:rPr>"
        f"<w:t>{page_str}</w:t></w:r>"
        f'<w:r><w:rPr><w:noProof/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
        f"</w:hyperlink>"
        f"</w:p>"
    )
    return parse_xml(xml)


def populate_toc_tof_tot(
    doc,
    front_entries: list[tuple[int, str, str, str]],
    tracker: ReportTracker,
    page_lookup: dict[str, str],
):
    """Đổ toàn bộ dữ liệu MỤC LỤC (w:sdt), DANH MỤC HÌNH ẢNH và DANH MỤC BẢNG chuẩn OOXML."""
    all_toc = front_entries + tracker.toc_entries

    # 1. Cập nhật w:sdt (MỤC LỤC)
    for child in doc.element.body:
        if child.tag == qn("w:sdt"):
            sdt_content = child.find(qn("w:sdtContent"))
            if sdt_content is not None:
                for old_c in list(sdt_content):
                    sdt_content.remove(old_c)
                for idx, (lvl, disp, bm, _) in enumerate(all_toc):
                    style_id = f"TOC{lvl}"
                    pg = page_lookup.get(bm, "1")
                    instr = 'TOC \\h \\o "1-3"' if idx == 0 else None
                    sdt_content.append(_make_toc_entry_p_xml(style_id, disp, bm, pg, instr))
                # Đóng field TOC ở paragraph cuối của sdtContent
                end_p = parse_xml(f'<w:p xmlns:w="{W_NS}"><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
                sdt_content.append(end_p)
            break

    # 2. Cập nhật DANH MỤC HÌNH ẢNH và DANH MỤC BẢNG
    p_tof_heading = None
    p_tot_heading = None
    for p in doc.paragraphs:
        t = p.text.strip()
        if t == "DANH MỤC HÌNH ẢNH":
            p_tof_heading = p
        elif t == "DANH MỤC BẢNG":
            p_tot_heading = p

    if p_tof_heading is not None:
        # Làm sạch mọi fldChar cũ còn sót trong p_tof_heading
        for r in list(p_tof_heading._p.findall(qn("w:r"))):
            if r.find(qn("w:fldChar")) is not None or r.find(qn("w:instrText")) is not None:
                p_tof_heading._p.remove(r)

        anchor = p_tof_heading._p
        last_p = None
        for idx, (lbl, desc, bm, _) in enumerate(tracker.fig_entries):
            pg = page_lookup.get(bm, "1")
            instr = 'TOC \\h \\z \\c "Hình"' if idx == 0 else None
            new_p = _make_toc_entry_p_xml("TableofFigures", f"{lbl} {desc}", bm, pg, instr)
            anchor.addnext(new_p)
            anchor = new_p
            last_p = new_p
        if last_p is not None:
            last_p.append(parse_xml(f'<w:r xmlns:w="{W_NS}"><w:fldChar w:fldCharType="end"/></w:r>'))

    if p_tot_heading is not None:
        for r in list(p_tot_heading._p.findall(qn("w:r"))):
            if r.find(qn("w:fldChar")) is not None or r.find(qn("w:instrText")) is not None:
                p_tot_heading._p.remove(r)

        anchor = p_tot_heading._p
        last_p = None
        for idx, (lbl, desc, bm, _) in enumerate(tracker.tbl_entries):
            pg = page_lookup.get(bm, "1")
            instr = 'TOC \\h \\z \\c "Bảng"' if idx == 0 else None
            new_p = _make_toc_entry_p_xml("TableofFigures", f"{lbl} {desc}", bm, pg, instr)
            anchor.addnext(new_p)
            anchor = new_p
            last_p = new_p
        if last_p is not None:
            last_p.append(parse_xml(f'<w:r xmlns:w="{W_NS}"><w:fldChar w:fldCharType="end"/></w:r>'))


# =============================================================================
# HÀM BUILD BÁO CÁO (HỖ TRỢ 2-PASS ĐỒNG BỘ SỐ TRANG THỰC TẾ)
# =============================================================================

def build_docx_once(template_path: Path, fig_root: Path, output_path: Path, page_lookup: dict[str, str]):
    doc = Document(str(template_path))
    tracker = ReportTracker()

    # Bật keepNext & keepLines cho toàn bộ Heading 1, 2, 3 để không mồ côi tiêu đề cuối trang
    for h_style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        if h_style_name in doc.styles:
            st_pPr = doc.styles[h_style_name].element.get_or_add_pPr()
            if st_pPr.find(qn("w:keepNext")) is None:
                st_pPr.append(OxmlElement("w:keepNext"))
            if st_pPr.find(qn("w:keepLines")) is None:
                st_pPr.append(OxmlElement("w:keepLines"))

    # =========================================================================
    # 1. TRANG BÌA (SECTION 0) – GỌN ĐÚNG 1 TRANG DUY NHẤT
    # =========================================================================
    replace_para_text_keep_format(
        doc.paragraphs[10],
        "HỆ THỐNG PHÂN TÍCH, PHÂN LOẠI VÀ PHÁT HIỆN TẾ BÀO MÁU QUA ẢNH KÍNH HIỂN VI",
    )
    replace_para_text_keep_format(doc.paragraphs[13], "TP. Hồ Chí Minh, tháng 12 năm 2026")

    replace_para_text_keep_format(doc.tables[0].rows[1].cells[1].paragraphs[0], "[Điền mã lớp học phần]")
    replace_para_text_keep_format(doc.tables[0].rows[2].cells[1].paragraphs[0], "HKI — Năm học 2026–2027")
    replace_para_text_keep_format(doc.tables[0].rows[3].cells[1].paragraphs[0], "[Điền tên/số nhóm]")

    # =========================================================================
    # 2. FRONT MATTER (SECTION 1) – GỌN ĐẸP, ĐỒNG BỘ BẢNG & DANH MỤC
    # =========================================================================
    replace_para_text_keep_format(doc.paragraphs[16], "HỌC KÌ 1, NĂM HỌC: 2026 – 2027")
    replace_para_text_keep_format(doc.paragraphs[17], "Nhóm số: [Điền số nhóm].")
    replace_para_text_keep_format(
        doc.paragraphs[18],
        "Tên đề tài: HỆ THỐNG PHÂN TÍCH, PHÂN LOẠI VÀ PHÁT HIỆN TẾ BÀO MÁU QUA ẢNH KÍNH HIỂN VI",
    )
    replace_para_text_keep_format(doc.paragraphs[31], "Giảng viên chấm điểm")

    # Table 1: Danh sách 3 thành viên (đồng bộ định dạng cả 3 hàng, gọn trong đúng trang i)
    t_mem = doc.tables[1]
    members_data = [
        ("1", "Lại Trọng Minh Trường (Mục 1.1, 1.2, 1.3, 2.1)", "21110934", "100%"),
        ("2", "[Họ tên Thành viên 2] (Mục 1.4, 1.5)", "[MSSV]", "100%"),
        ("3", "[Họ tên Thành viên 3] (Mục 2.2, 2.3, 2.4, 2.5)", "[MSSV]", "100%"),
    ]
    while len(t_mem.rows) < 1 + len(members_data):
        t_mem.add_row()
    set_row_cant_split(t_mem.rows[0])
    for c in t_mem.rows[0].cells:
        set_cell_margins(c, top=60, bottom=60, left=80, right=80)
        for p in c.paragraphs:
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15

    for r_i, (stt, name_m, mssv, rate) in enumerate(members_data, start=1):
        row = t_mem.rows[r_i]
        set_row_cant_split(row)
        vals = [stt, name_m, mssv, rate]
        aligns = [
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ]
        for c_i, (val, al) in enumerate(zip(vals, aligns)):
            cell = row.cells[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=55, bottom=55, left=90, right=90)
            p = cell.paragraphs[0]
            replace_para_text_keep_format(p, val)
            p.alignment = al
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15

    # Lời cảm ơn
    replace_para_text_keep_format(
        doc.paragraphs[34],
        "Nhóm xin gửi lời cảm ơn chân thành đến cô Võ Lê Phúc Hậu, giảng viên môn Xử lý Ảnh Số, đã tận tình hướng dẫn và định hướng trong suốt quá trình thực hiện đồ án. Những kiến thức nền tảng được truyền đạt trong môn học cùng với các góp ý chuyên môn của cô đã giúp nhóm xây dựng được quy trình xử lý ảnh và nhận dạng tế bào máu bài bản, có tính ứng dụng thực tiễn cao trong lĩnh vực xét nghiệm huyết học.",
    )

    # Rút gọn 2 dòng trống thừa trên Trang bìa (p[5], p[11]) & 3 dòng thừa ở Trang thành viên (p[22], p[28], p[29])
    # Lưu tham chiếu element trước khi xóa để tuyệt đối không trượt chỉ số!
    spacer_to_remove = [
        doc.paragraphs[5]._p,
        doc.paragraphs[11]._p,
        doc.paragraphs[22]._p,
        doc.paragraphs[28]._p,
        doc.paragraphs[29]._p,
    ]
    # Đồng thời gom toàn bộ các dòng tĩnh cũ của TOF (p[39..66]), TOT (p[68..80]), Heading1 rỗng p[81] và page-break p[82]
    old_tof_tot_elems = [doc.paragraphs[i]._p for i in list(range(39, 67)) + list(range(68, 83))]

    for elem in spacer_to_remove + old_tof_tot_elems:
        if elem.getparent() is not None:
            elem.getparent().remove(elem)

    # Đặt bookmark chuẩn + sang trang sạch sẽ cho các mục Front Matter
    front_entries = []
    front_titles = {
        "DANH SÁCH THÀNH VIÊN": ("_Toc_FM_Members", False),
        "LỜI CẢM ƠN": ("_Toc_FM_Thanks", False),
        "MỤC LỤC": ("_Toc_FM_TOC", False),
        "DANH MỤC HÌNH ẢNH": ("_Toc_FM_TOF", True),
        "DANH MỤC BẢNG": ("_Toc_FM_TOT", False),
        "DANH MỤC TỪ VIẾT TẮT": ("_Toc_FM_Abbr", True),
    }
    for p in doc.paragraphs:
        t = p.text.strip()
        if t in front_titles:
            bm_name, need_pb = front_titles[t]
            add_bookmark(p, bm_name, tracker.next_bm_id())
            if need_pb:
                set_page_break_before(p, True)
            if t == "DANH MỤC BẢNG":
                p.paragraph_format.space_before = Pt(18)
            front_entries.append((1, t, bm_name, t))

    # Cập nhật Table 2: Danh mục từ viết tắt (bật tblHeader + cantSplit để không bao giờ đứt đôi hàng HOG!)
    abbr_list = [
        ("BCCD", "Blood Cell Count and Detection – Bộ dữ liệu đếm và phát hiện tế bào máu"),
        ("BGR / RGB", "Blue-Green-Red / Red-Green-Blue – Không gian màu cơ bản"),
        ("CLAHE", "Contrast Limited Adaptive Histogram Equalization – Cân bằng tương phản thích ứng cục bộ"),
        ("CNN", "Convolutional Neural Network – Mạng nơ-ron tích chập"),
        ("GLCM", "Gray-Level Co-occurrence Matrix – Ma trận đồng xuất hiện mức xám"),
        ("Grad-CAM", "Gradient-weighted Class Activation Mapping – Bản đồ kích hoạt giải thích AI"),
        ("HOG", "Histogram of Oriented Gradients – Biểu đồ hướng Gradient"),
        ("HSV", "Hue – Saturation – Value – Không gian màu theo sắc độ, độ bão hòa và độ sáng"),
        ("IoU", "Intersection over Union – Tỉ số phần giao trên phần hợp của khung dự đoán"),
        ("LAB (CIE-Lab)", "Không gian màu tách biệt độ sáng L và hai kênh sắc độ đối lập a, b"),
        ("mAP", "Mean Average Precision – Độ chính xác trung bình cho bài toán phát hiện đối tượng"),
        ("RBC", "Red Blood Cell – Tế bào Hồng cầu"),
        ("ROI", "Region of Interest – Vùng ảnh quan tâm chứa tế bào bạch cầu"),
        ("SVM", "Support Vector Machine – Máy vector hỗ trợ"),
        ("WBC", "White Blood Cell – Tế bào Bạch cầu"),
        ("YOLO", "You Only Look Once – Kiến trúc mạng phát hiện đối tượng một giai đoạn"),
    ]
    t_abbr = doc.tables[2]
    while len(t_abbr.rows) > 1 + len(abbr_list):
        t_abbr._tbl.remove(t_abbr.rows[-1]._tr)
    while len(t_abbr.rows) < 1 + len(abbr_list):
        t_abbr.add_row()
    set_row_header(t_abbr.rows[0])
    set_row_cant_split(t_abbr.rows[0])
    for i, (k, v) in enumerate(abbr_list, start=1):
        row = t_abbr.rows[i]
        set_row_cant_split(row)
        p0 = row.cells[0].paragraphs[0]
        p1 = row.cells[1].paragraphs[0]
        replace_para_text_keep_format(p0, k)
        replace_para_text_keep_format(p1, v)
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(2)
        p0.paragraph_format.space_after = Pt(2)
        p0.paragraph_format.line_spacing = 1.15
        p1.paragraph_format.space_before = Pt(2)
        p1.paragraph_format.space_after = Pt(2)
        p1.paragraph_format.line_spacing = 1.15
        if p0.runs:
            p0.runs[0].bold = True

    # Xóa <w:br w:type="page"/> dư thừa bên trong paragraph chứa Section Break trước Chương 1
    for p in doc.paragraphs:
        if p._p.pPr is not None and p._p.pPr.find(qn("w:sectPr")) is not None:
            for br in list(p._p.findall(".//" + qn("w:br"))):
                br.getparent().remove(br)

    # =========================================================================
    # 3. XÓA NỘI DUNG CŨ CỦA SECTION 2 (GIỮ NGUYÊN w:sectPr CUỐI TÀI LIỆU)
    # =========================================================================
    sect2_start = None
    for p in doc.paragraphs:
        if p.text.strip() == "GIỚI THIỆU ĐỀ TÀI":
            sect2_start = p._element
            break

    body = doc.element.body
    deleting = False
    for child in list(body):
        if child is sect2_start:
            deleting = True
        if deleting and child.tag != qn("w:sectPr"):
            body.remove(child)

    # =========================================================================
    # 4. XÂY DỰNG NỘI DUNG 7 CHƯƠNG + TÀI LIỆU THAM KHẢO CHUẨN IEEE
    # =========================================================================

    # -------------------------------------------------------------------------
    # CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "GIỚI THIỆU ĐỀ TÀI", page_break=False)

    add_h2(doc, tracker, "Đặt vấn đề")
    add_body(
        doc,
        "Xét nghiệm phết máu ngoại vi dưới kính hiển vi quang học là một trong những kỹ thuật cận lâm sàng nền tảng và phổ biến nhất trong huyết học để đánh giá tình trạng sức khỏe tổng quát cũng như sàng lọc nhiều bệnh lý nguy hiểm như nhiễm khuẩn, nhiễm ký sinh trùng, dị ứng, thiếu máu và ung thư máu (Leukemia). Trên tiêu bản nhuộm Giemsa hoặc Wright, máu ngoại vi bao gồm ba thành phần tế bào hữu hình chính: Hồng cầu (Red Blood Cell – RBC), Bạch cầu (White Blood Cell – WBC) và Tiểu cầu (Platelets). Trong đó, việc xác định tỉ lệ các dòng bạch cầu (công thức bạch cầu gồm Neutrophil, Eosinophil, Lymphocyte, Monocyte) và định lượng số lượng tế bào đóng vai trò sống còn trong chẩn đoán lâm sàng [1].",
    )
    add_body(
        doc,
        "Tuy nhiên, trong thực tế tại nhiều cơ sở y tế, quy trình soi kính hiển vi, phân loại và đếm tế bào máu vẫn còn phụ thuộc lớn vào thao tác thủ công của kỹ thuật viên xét nghiệm. Phương pháp thủ công tồn tại nhiều hạn chế: tốn nhiều thời gian, năng suất thấp khi số lượng mẫu lớn, dễ xảy ra sai sót do mỏi mắt, và kết quả mang tính chủ quan phụ thuộc vào kinh nghiệm của người đọc tiêu bản. Bên cạnh đó, chất lượng ảnh kính hiển vi thực tế chịu tác động mạnh từ nhiều yếu tố vật lý như ánh sáng đèn kính hiển vi không đồng đều (hiện tượng vignetting tối ở 4 góc), độ đậm nhạt thuốc nhuộm khác nhau giữa các phòng xét nghiệm, cặn thuốc nhuộm tạo nhiễu nền, và hiện tượng các tế bào nằm sát hoặc chồng lấp lên nhau [2].",
    )
    add_body(
        doc,
        "Sự kết hợp giữa các kỹ thuật Xử lý ảnh số cổ điển (lọc bảo toàn biên, biến đổi không gian màu, cân bằng tương phản cục bộ, phân ngưỡng tự động, xử lý hình thái học và giải thuật Watershed) với các mô hình Học sâu (Deep Learning – CNN và Object Detection) mở ra hướng giải quyết tự động hóa hiệu quả, chính xác và có khả năng giải thích trực quan cho bác sĩ. Đây chính là động lực để nhóm thực hiện đề tài “Hệ thống phân tích, phân loại và phát hiện tế bào máu qua ảnh kính hiển vi”.",
    )

    add_h2(doc, tracker, "Mục tiêu đề tài")
    add_body(
        doc,
        "Đồ án hướng tới xây dựng một hệ thống xử lý ảnh và nhận dạng tế bào máu hoàn chỉnh gồm 02 Module hoạt động song song (kiến trúc Dual-Mode), đáp ứng đầy đủ cả bài toán phân loại chuyên sâu lẫn phát hiện – đếm tế bào:",
    )
    add_bullet(
        doc,
        "Module 1 – Phân loại chuyên sâu 4 dòng Bạch cầu (Classification): ",
        "Xây dựng pipeline tiền xử lý nâng cao chất lượng ảnh (Bilateral Filter, CLAHE trên kênh L), phân đoạn cô lập nhân bạch cầu (Hybrid HSV+LAB, Otsu, Morphology, Watershed), trích xuất đặc trưng cổ điển và huấn luyện mô hình Học sâu (MobileNetV2, ResNet50) để phân loại chính xác 4 dòng bạch cầu: Eosinophil, Lymphocyte, Monocyte và Neutrophil.",
    )
    add_bullet(
        doc,
        "Module 2 – Phát hiện và đếm 3 loại tế bào máu (Detection & Counting): ",
        "Chuẩn hóa bộ dữ liệu BCCD (Pascal VOC sang định dạng YOLO) và huấn luyện mô hình phát hiện đối tượng YOLOv8s nhằm tự động khoanh vùng và đếm đồng thời cả 3 thành phần tế bào máu: Hồng cầu (RBC), Bạch cầu (WBC) và Tiểu cầu (Platelets).",
    )
    add_bullet(
        doc,
        "Đánh giá khoa học và xây dựng ứng dụng Demo: ",
        "So sánh hiệu năng giữa phương pháp học máy cổ điển (Baseline) với Học sâu, đánh giá độ bền vững trên các điều kiện nhiễu/mờ/thiếu sáng, đề xuất cải tiến và triển khai ứng dụng Demo hiển thị trực quan từng ảnh trung gian của pipeline xử lý.",
    )

    add_h2(doc, tracker, "Phạm vi đề tài")
    add_body(
        doc,
        "Về dữ liệu, đồ án sử dụng 02 bộ dữ liệu ảnh kính hiển vi công khai có cùng nguồn gốc BCCD: bộ Blood Cell Images trên Kaggle (12.444 ảnh phân loại 4 dòng bạch cầu) [3] và bộ BCCD_Dataset chính chủ trên GitHub (364 ảnh với 4.886 nhãn khung chữ nhật cho RBC, WBC, Platelets) [4]. Về phạm vi kỹ thuật, hệ thống tập trung vào xử lý ảnh tĩnh 2D chụp từ kính hiển vi quang học nhuộm Giemsa/Wright; phần phân loại bạch cầu tập trung vào 4 dòng chiếm tỉ lệ lớn nhất trong máu ngoại vi (chưa mở rộng sang Basophil do số lượng mẫu quá hiếm trong bộ dữ liệu chuẩn). Hệ thống mang tính chất nghiên cứu học thuật và hỗ trợ tham khảo, không thay thế kết luận chẩn đoán cuối cùng của bác sĩ chuyên khoa.",
    )

    add_h2(doc, tracker, "Cấu trúc báo cáo")
    add_body(doc, "Báo cáo được tổ chức thành 7 chương chính và phần Tài liệu tham khảo chuẩn IEEE:")
    for ch_num, ch_desc in [
        ("Chương 1 – Giới thiệu đề tài: ", "Trình bày bối cảnh xét nghiệm huyết học, đặt vấn đề, mục tiêu và phạm vi nghiên cứu."),
        ("Chương 2 – Tổng quan lý thuyết xử lý ảnh: ", "Hệ thống hóa cơ sở toán học của không gian màu, lọc nhiễu, CLAHE, phân ngưỡng Otsu, hình thái học, Watershed, trích đặc trưng cổ điển, CNN, Transfer Learning và YOLOv8."),
        ("Chương 3 – Mô tả bài toán và dataset: ", "Phân tích đặc điểm sinh học – kỹ thuật ảnh đầu vào, khảo sát phân bố dữ liệu (EDA), phương pháp chia tập chuẩn khoa học và chuyển đổi nhãn."),
        ("Chương 4 – Phương pháp đề xuất và mô hình: ", "Trình bày sơ đồ pipeline tổng thể, chi tiết các bước tiền xử lý, phân đoạn lai ghép Hybrid HSV+LAB, mã giả thuật toán, kiến trúc mô hình chính và đề xuất cải tiến."),
        ("Chương 5 – Thực nghiệm – kết quả – so sánh: ", "Trình bày thiết lập huấn luyện, so sánh Baseline với Deep Learning, đánh giá định lượng/định tính và khảo sát độ bền vững (Ablation Study)."),
        ("Chương 6 – Demo ứng dụng: ", "Mô tả kiến trúc phần mềm, giao diện người dùng và minh họa trực quan các ảnh trung gian."),
        ("Chương 7 – Kết luận và hướng phát triển: ", "Tổng kết kết quả đạt được, hạn chế thực tế và định hướng mở rộng."),
    ]:
        add_bullet(doc, ch_num, ch_desc)

    # -------------------------------------------------------------------------
    # CHƯƠNG 2: TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH", page_break=True)

    add_h2(doc, tracker, "Không gian màu trong xử lý ảnh y tế (RGB, HSV, CIE-Lab)")
    add_body(
        doc,
        "Ảnh màu kỹ thuật số thường được lưu trữ dưới dạng ma trận 3 chiều *{H} × *{W} × 3 trong không gian màu RGB (Red – Green – Blue), mỗi kênh có miền giá trị nguyên 8-bit từ 0 đến 255 (lưu ý thư viện OpenCV đọc ảnh theo thứ tự kênh BGR) [5]. Mặc dù phổ biến cho hiển thị, không gian RGB có nhược điểm nghiêm trọng trong phân tích ảnh hiển vi: thông tin màu sắc (chrominance) và cường độ sáng (luminance) bị dính chặt vào nhau. Khi cường độ đèn kính hiển vi thay đổi hoặc xuất hiện hiện tượng tối góc (vignetting), giá trị cả 3 kênh R, G, B của cùng một nhân tế bào đều biến thiên mạnh, khiến việc phân ngưỡng theo màu trên RGB thiếu ổn định.",
    )
    add_body(
        doc,
        "Để khắc phục, hai không gian màu tách biệt độ sáng và sắc độ được ứng dụng rộng rãi trong xử lý ảnh tế bào máu:",
    )
    add_bullet(
        doc,
        "Không gian màu HSV (Hue – Saturation – Value): ",
        "Tách riêng Sắc độ *{H} (màu sắc thuần trên vòng tròn 0°–360°, trong OpenCV lượng tử hóa theo bước nhảy 2° về đoạn [0, 179] để vừa kiểu uint8), Độ bão hòa *{S} (0 là trắng/xám, 255 là màu tinh khiết đậm nhất) và Độ sáng *{V}. Trên tiêu bản nhuộm Giemsa, nền huyết tương gần như không màu (*{S} rất thấp), trong khi nhân bạch cầu bắt thuốc nhuộm tím đậm có giá trị *{S} rất cao và *{H} nằm gọn trong dải màu tím-xanh [95, 168].",
    )
    add_bullet(
        doc,
        "Không gian màu CIE-Lab (L*a*b*): ",
        "Được thiết kế bám sát sinh lý thị giác người với kênh *{L} biểu diễn độc lập Độ sáng (0–255 trong OpenCV), kênh *{a} biểu diễn trục màu đối lập Xanh lá (giá trị nhỏ) ↔ Đỏ/Tía (giá trị lớn), và kênh *{b} biểu diễn trục Xanh dương (< 128) ↔ Vàng (> 128). Kênh *{L} là đối tượng lý tưởng để cân bằng tương phản mà không làm lệch màu nhuộm, còn kênh *{b} tách biệt rõ rệt Hồng cầu (nghiêng hồng-vàng, *{b} > 128) khỏi nhân Bạch cầu (nghiêng tím-xanh dương, *{b} < 128) [5].",
    )

    add_h2(doc, tracker, "Các kỹ thuật khử nhiễu và tăng cường chất lượng ảnh")

    add_h3(doc, tracker, "Lọc khử nhiễu không gian và Bộ lọc Bilateral bảo toàn biên")
    add_body(
        doc,
        "Ảnh kính hiển vi thường tồn tại nhiễu cảm biến camera và nhiễu hạt nền. Bộ lọc Gaussian Blur làm mượt ảnh bằng tích chập nhân chuẩn 2D nhưng gây mờ đồng đều cả đường biên nhân và hạt bào tương. Bộ lọc Trung vị (Median Filter) hiệu quả với nhiễu muối tiêu nhưng dễ làm bệt kết cấu hạt mịn của bạch cầu ái toan (Eosinophil).",
    )
    add_body(
        doc,
        "Bộ lọc Bilateral (Tomasi và Manduchi, 1998) [6] là bộ lọc phi tuyến bảo toàn biên (Edge-Preserving Filter), khắc phục triệt để nhược điểm của Gaussian Blur bằng cách kết hợp đồng thời hai hàm trọng số: khoảng cách hình học (*{σ}_{*S}) và độ sai khác cường độ màu (*{σ}_{*C}). Tại mỗi điểm ảnh *{p}, giá trị sau lọc *{I}_{filtered}(*{p}) được tính trên vùng lân cận Ω(*{p}) theo công thức:",
    )

    # Công thức OMML (2.1): Bilateral Filter (dùng <m:d> chuẩn cho trị tuyệt đối & chuẩn Euclid để không lỗi StarMath)
    norm_pq = f'<m:d><m:dPr><m:begChr m:val="‖"/><m:endChr m:val="‖"/></m:dPr><m:e>{_m_r("p")}{_m_r(" − ", False)}{_m_r("q")}</m:e></m:d>'
    abs_ipq = (
        f'<m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr><m:e>'
        f'{_m_r("I")}<m:d><m:e>{_m_r("p")}</m:e></m:d>{_m_r(" − ", False)}{_m_r("I")}<m:d><m:e>{_m_r("q")}</m:e></m:d>'
        f'</m:e></m:d>'
    )
    g_sigma_s = f'<m:sSub><m:e>{_m_r("G")}</m:e><m:sub><m:sSub><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("S")}</m:sub></m:sSub></m:sub></m:sSub>'
    g_sigma_c = f'<m:sSub><m:e>{_m_r("G")}</m:e><m:sub><m:sSub><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("C")}</m:sub></m:sSub></m:sub></m:sSub>'

    eq_bilateral_xml = (
        f'<m:sSub><m:e>{_m_r("I")}</m:e><m:sub>{_m_r("filtered", False)}</m:sub></m:sSub>'
        f'<m:d><m:e>{_m_r("p")}</m:e></m:d>{_m_r(" = ", False)}'
        f'<m:f><m:num>{_m_r("1", False)}</m:num><m:den><m:sSub><m:e>{_m_r("W")}</m:e><m:sub>{_m_r("p")}</m:sub></m:sSub></m:den></m:f>'
        f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
        f'<m:sub>{_m_r("q")}{_m_r("∈Ω(", False)}{_m_r("p")}{_m_r(")", False)}</m:sub>'
        f'<m:sup/>'
        f'<m:e>'
        f'{_m_r("I")}<m:d><m:e>{_m_r("q")}</m:e></m:d>{_m_r(" · ", False)}'
        f'{g_sigma_s}<m:d><m:e>{norm_pq}</m:e></m:d>{_m_r(" · ", False)}'
        f'{g_sigma_c}<m:d><m:e>{abs_ipq}</m:e></m:d>'
        f'</m:e></m:nary>'
    )
    add_equation_row(doc, eq_bilateral_xml, "2.1")

    # Công thức OMML (2.2) & (2.3): Tách riêng từng dòng cho 2 nhân Gaussian không gian và màu sắc để thoáng đẹp tuyệt đối
    eq_kernel_s_xml = (
        f'{g_sigma_s}<m:d><m:e>{norm_pq}</m:e></m:d>{_m_r(" = exp", False)}'
        f'<m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr><m:e>'
        f'{_m_r("−", False)}<m:f><m:num><m:sSup><m:e>{norm_pq}</m:e><m:sup>{_m_r("2", False)}</m:sup></m:sSup></m:num>'
        f'<m:den>{_m_r("2", False)}<m:sSubSup><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("S")}</m:sub><m:sup>{_m_r("2", False)}</m:sup></m:sSubSup></m:den></m:f>'
        f'</m:e></m:d>'
    )
    add_equation_row(doc, eq_kernel_s_xml, "2.2")

    eq_kernel_c_xml = (
        f'{g_sigma_c}<m:d><m:e>{abs_ipq}</m:e></m:d>{_m_r(" = exp", False)}'
        f'<m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr><m:e>'
        f'{_m_r("−", False)}<m:f><m:num><m:sSup><m:e>{abs_ipq}</m:e><m:sup>{_m_r("2", False)}</m:sup></m:sSup></m:num>'
        f'<m:den>{_m_r("2", False)}<m:sSubSup><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("C")}</m:sub><m:sup>{_m_r("2", False)}</m:sup></m:sSubSup></m:den></m:f>'
        f'</m:e></m:d>'
    )
    add_equation_row(doc, eq_kernel_c_xml, "2.3")

    add_body(doc, "Trong đó:", first_line_indent=0.0)
    add_where_item(doc, "*{G}_{*σS}(‖*{p} − *{q}‖)", "Trọng số khoảng cách không gian theo độ lệch chuẩn hình học *{σ}_{*S} (sigmaSpace).")
    add_where_item(doc, "*{G}_{*σC}(|*{I}(*{p}) − *{I}(*{q})|)", "Trọng số tương đồng cường độ màu theo độ lệch chuẩn sắc độ *{σ}_{*C} (sigmaColor).")
    add_where_item(doc, "*{W}_{*p}", "Tổng các trọng số tích hợp tại lân cận Ω(*{p}) dùng để chuẩn hóa độ sáng không đổi.")

    add_body(
        doc,
        "Khi *{q} nằm trên cùng vùng nền phẳng với *{p}, độ chênh lệch màu nhỏ nên trọng số lớn, nhiễu được làm mịn sạch. Ngược lại, khi *{p} và *{q} nằm ở hai phía của đường biên nhân bạch cầu (màu tím đậm tiếp giáp nền sáng), thừa số màu *{G}_{*σC} suy giảm nhanh về 0, ngăn không cho giá trị màu trộn lẫn qua biên và giữ nguyên độ sắc nét của màng nhân.",
    )

    add_h3(doc, tracker, "Cân bằng tương phản thích ứng cục bộ (CLAHE)")
    add_body(
        doc,
        "Cân bằng Histogram toàn cục (Global Histogram Equalization – HE) sử dụng hàm phân bố tích lũy (CDF) để kéo giãn dải mức xám trên toàn ảnh. Tuy nhiên trên ảnh tế bào máu, vùng nền huyết tương chiếm diện tích rất lớn và đồng đều nên tạo ra cột histogram rất cao; Global HE kéo giãn mạnh vùng này khiến nhiễu nền bị khuếch đại và nhân bạch cầu bị tối bệt.",
    )
    add_body(
        doc,
        "Thuật toán CLAHE (Contrast Limited Adaptive Histogram Equalization – Zuiderveld, 1994) [7] giải quyết vấn đề này bằng hai cơ chế: (1) Chia ảnh thành lưới các ô cục bộ (tileGridSize, ví dụ 8 × 8 = 64 ô) và cân bằng histogram riêng trên từng ô, sau đó dùng nội suy song tuyến tính (Bilinear Interpolation) để xóa đường ghép nối giữa các ô; (2) Giới hạn độ tương phản thông qua ngưỡng cắt trần clipLimit — mọi cột histogram vượt quá ngưỡng bị cắt ngọn và phân bố đều sang các mức xám khác, qua đó tăng rõ độ sắc nét cấu trúc hạt tế bào mà vẫn khống chế hoàn toàn nhiễu nền.",
    )

    add_h3(doc, tracker, "Nội suy ảnh (INTER_AREA) và Tăng cường dữ liệu (Data Augmentation)")
    add_body(
        doc,
        "Khi thay đổi kích thước ảnh về kích thước chuẩn đầu vào mạng nơ-ron (224 × 224), việc chọn phương pháp nội suy ảnh hưởng trực tiếp tới chất lượng biên tế bào. Phương pháp nội suy lân cận gần nhất (INTER_NEAREST) chỉ chọn 1 điểm ảnh gốc gần nhất nên dễ phát sinh hiện tượng răng cưa bậc thang (aliasing) và vỡ hạt bào tương. Ngược lại, phương pháp nội suy theo vùng diện tích (INTER_AREA) tính trung bình có trọng số tất cả các điểm ảnh gốc tương ứng với mỗi điểm ảnh đích, đóng vai trò như một bộ lọc chống răng cưa tự nhiên giúp viền tế bào tròn mượt [5].",
    )
    add_body(
        doc,
        "Data Augmentation giúp mở rộng sự đa dạng dữ liệu huấn luyện và giảm overfitting. Đối với ảnh tế bào máu vi thể, các phép biến đổi hình học bảo toàn góc nhìn (lật ngang, lật dọc, xoay góc, thu phóng nhẹ, thay đổi độ sáng nhẹ) hoàn toàn hợp lệ vì tế bào có cấu trúc gần hình cầu và không có hướng chuẩn cố định dưới kính hiển vi. Ngược lại, cần tránh biến đổi sắc độ màu (Hue Shift) cường độ mạnh vì sẽ làm sai lệch màu thuốc nhuộm đặc trưng (ví dụ làm mất sắc đỏ-cam của hạt Eosinophil).",
    )

    add_h2(doc, tracker, "Phân đoạn ảnh và Xử lý hình thái học")

    add_h3(doc, tracker, "Phân ngưỡng tự động Otsu")
    add_body(
        doc,
        "Thuật toán Otsu (1979) [8] tự động tìm ngưỡng nhị phân tối ưu *{T}^{∗} trong đoạn [0, 255] cho ảnh có phân bố histogram hai đỉnh (lớp nền *{C}_{0} và lớp đối tượng *{C}_{1}) bằng cách cực đại hóa phương sai giữa hai lớp (Between-class Variance):",
    )

    # Công thức OMML (2.4) & (2.5): Tách 2 dòng riêng cho Phương sai giữa hai lớp Otsu & Ngưỡng tối ưu T*
    eq_otsu_var_xml = (
        f'<m:sSubSup><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("B")}</m:sub><m:sup>{_m_r("2", False)}</m:sup></m:sSubSup>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>{_m_r(" = ", False)}'
        f'<m:sSub><m:e>{_m_r("ω")}</m:e><m:sub>{_m_r("0", False)}</m:sub></m:sSub>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>{_m_r(" · ", False)}'
        f'<m:sSub><m:e>{_m_r("ω")}</m:e><m:sub>{_m_r("1", False)}</m:sub></m:sSub>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>{_m_r(" · ", False)}'
        f'<m:sSup><m:e><m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val="]"/></m:dPr><m:e>'
        f'<m:sSub><m:e>{_m_r("μ")}</m:e><m:sub>{_m_r("0", False)}</m:sub></m:sSub>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>{_m_r(" − ", False)}'
        f'<m:sSub><m:e>{_m_r("μ")}</m:e><m:sub>{_m_r("1", False)}</m:sub></m:sSub>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>'
        f'</m:e></m:d></m:e><m:sup>{_m_r("2", False)}</m:sup></m:sSup>'
    )
    add_equation_row(doc, eq_otsu_var_xml, "2.4")

    eq_otsu_argmax_xml = (
        f'<m:sSup><m:e>{_m_r("T")}</m:e><m:sup>{_m_r("∗", False)}</m:sup></m:sSup>'
        f'{_m_r(" = ", False)}'
        f'<m:limLow><m:e>{_m_r("arg max", False)}</m:e>'
        f'<m:lim>{_m_r("0 ≤ ", False)}{_m_r("T")}{_m_r(" ≤ 255", False)}</m:lim></m:limLow>'
        f'{_m_r(" ", False)}'
        f'<m:sSubSup><m:e>{_m_r("σ")}</m:e><m:sub>{_m_r("B")}</m:sub><m:sup>{_m_r("2", False)}</m:sup></m:sSubSup>'
        f'<m:d><m:e>{_m_r("T")}</m:e></m:d>'
    )
    add_equation_row(doc, eq_otsu_argmax_xml, "2.5")

    add_body(doc, "Trong đó:", first_line_indent=0.0)
    add_where_item(doc, "*{ω}_{0}(*{T}), *{ω}_{1}(*{T})", "Xác suất xuất hiện (tỉ lệ số lượng pixel) của lớp nền *{C}_{0} ([0, *{T}]) và lớp đối tượng *{C}_{1} ([*{T} + 1, 255]).")
    add_where_item(doc, "*{μ}_{0}(*{T}), *{μ}_{1}(*{T})", "Cường độ mức xám trung bình tương ứng của hai lớp *{C}_{0} và *{C}_{1} tại ngưỡng chia *{T}.")

    add_body(
        doc,
        "Lưu ý ngoại lệ quan trọng: Otsu luôn giả định ảnh tồn tại cả nền và đối tượng nên nếu ảnh trống trơn (không chứa bạch cầu), thuật toán vẫn bị ép chia đôi nền nhiễu ở ngưỡng rất nhỏ. Do đó trong cài đặt thực tế cần bổ sung điều kiện chặn ngưỡng tối thiểu (ví dụ *{T}_{min} = 30).",
    )

    add_h3(doc, tracker, "Xử lý hình thái học (Morphological Operations)")
    add_body(
        doc,
        "Xử lý hình thái học tác động lên hình dạng của đối tượng trên ảnh nhị phân thông qua một phần tử cấu trúc (Structuring Element – Kernel, chọn dạng Elip cho tế bào tròn) [5]:",
    )
    add_bullet(doc, "Phép Co (Erosion) và Phép Giãn (Dilation): ", "Erosion gọt mỏng biên đối tượng trắng (xóa đốm nhiễu nhỏ ngoài nền), còn Dilation bồi đắp mở rộng biên (lấp khe hở nhỏ).")
    add_bullet(doc, "Phép Mở (Opening = Erosion → Dilation): ", "Loại bỏ hoàn toàn các đốm nhiễu trắng nhỏ ngoài nền (tiểu cầu, cặn thuốc nhuộm) nhưng vẫn bảo toàn kích thước tổng thể của nhân bạch cầu chính.")
    add_bullet(doc, "Phép Đóng (Closing = Dilation → Erosion): ", "Vá kín các lỗ đen rỗ bên trong nhân tế bào (do thuốc nhuộm ăn không đều) và làm mượt đường biên. Trong thực tế cần chạy Opening trước rồi mới chạy Closing để tránh việc các hạt bụi nằm gần nhau bị bước Giãn làm dính chùm lại.")

    add_h3(doc, tracker, "Giải thuật Watershed và Biến đổi khoảng cách (Distance Transform)")
    add_body(
        doc,
        "Khi hai tế bào nằm chạm vào nhau tạo thành một vùng liên thông hình số 8, phép đếm contour thông thường sẽ gộp nhầm thành 1 đối tượng. Giải thuật Marker-Controlled Watershed xem ảnh như địa hình lưu vực và cho nước dâng từ các “hạt giống” (markers) ở tâm từng tế bào; tại ranh giới hai dòng nước tiếp xúc sẽ hình thành con đê ngăn cách (gán nhãn −1 trong OpenCV) cắt đôi hai tế bào. Để tìm chính xác tâm các tế bào dính nhau, ta dùng phép biến đổi khoảng cách Euclid (Distance Transform) tính khoảng cách từ mỗi điểm trắng tới biên đen gần nhất: tâm tế bào đạt cực đại sáng nhất còn chỗ thắt eo có giá trị nhỏ hơn, nhờ đó lấy ngưỡng sẽ tách rời các hạt giống [5].",
    )

    add_h2(doc, tracker, "Trích xuất đặc trưng cổ điển và Học sâu (CNN, Transfer Learning, YOLOv8)")

    add_h3(doc, tracker, "Trích xuất đặc trưng hình thái, màu sắc, GLCM và HOG")
    add_body(
        doc,
        "Nhằm phục vụ các mô hình học máy cổ điển (như SVM, Random Forest làm mốc Baseline), mỗi tế bào sau phân đoạn được biểu diễn thành vector đặc trưng số gồm: (1) Đặc trưng hình thái học (Diện tích, Chu vi, Độ tròn Circularity = 4π·*{Area} / *{Perimeter}^{2}, Độ đặc Solidity = *{Area} / *{ConvexHullArea}, Số thùy nhân); (2) Thống kê màu sắc (Mean và Std trên 6 kênh HSV và LAB); (3) Đặc trưng vân bề mặt từ Ma trận đồng xuất hiện mức xám GLCM (Haralick et al., 1973) [9] gồm Contrast, Dissimilarity, Homogeneity, Energy, Correlation giúp phân biệt bào tương nhiều hạt thô với bào tương mịn; và (4) Biểu đồ hướng Gradient HOG (Dalal & Triggs, 2005) [10] mã hóa cấu trúc biên tổng thể của tế bào.",
    )

    add_h3(doc, tracker, "Mạng nơ-ron tích chập (CNN) và Transfer Learning (MobileNetV2, ResNet50)")
    add_body(
        doc,
        "Khác với học máy cổ điển phải thiết kế đặc trưng thủ công, Mạng nơ-ron tích chập (CNN) tự động học phân cấp đặc trưng từ thấp đến cao (cạnh, màu sắc → thùy nhân, mật độ hạt bào tương → loại tế bào) theo cơ chế End-to-End. Với quy mô dữ liệu y tế hàng nghìn ảnh, kỹ thuật Transfer Learning tận dụng trọng số đã huấn luyện trước trên bộ ImageNet (1,4 triệu ảnh) giúp hội tụ nhanh và giảm overfitting đáng kể. Hai kiến trúc tiêu biểu được lựa chọn là MobileNetV2 (Sandler et al., 2018) [11] sử dụng tích chập tách biệt theo chiều sâu (Depthwise Separable Convolution) siêu nhẹ và ResNet50 (He et al., 2016) [12] sử dụng kết nối tắt (Residual Connections: *{y} = *{F}(*{x}) + *{x}) giúp loại bỏ hiện tượng triệt tiêu đạo hàm ở mạng sâu 50 lớp.",
    )

    add_h3(doc, tracker, "Phát hiện đối tượng một giai đoạn với YOLOv8")
    add_body(
        doc,
        "Đối với bài toán phát hiện và đếm đồng thời nhiều tế bào trên cùng một vi trường (RBC, WBC, Platelets), kiến trúc YOLOv8 (Ultralytics, 2023) [13] thuộc họ detector một giai đoạn không dùng neo (Anchor-Free) với kiến trúc Backbone CSPDarknet cải tiến (khối C2f), Neck PANet/FPN đa tỉ lệ và Decoupled Head tách riêng nhánh phân loại và nhánh hồi quy khung bao. Hàm mất mát tổng hợp của YOLOv8 gồm 3 thành phần: Box Loss (CIoU), Classification Loss (BCE) và Distribution Focal Loss (DFL) giúp định vị chính xác cả các đối tượng kích thước rất nhỏ như Tiểu cầu.",
    )

    add_h2(doc, tracker, "Các chỉ số đánh giá mô hình")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 2.2 – 2.5 bổ sung",
        [
            "Trình bày công thức và ý nghĩa các chỉ số phân loại: Confusion Matrix, Accuracy, Precision, Recall, Macro-F1.",
            "Trình bày các chỉ số phát hiện đối tượng: IoU, Precision-Recall Curve, mAP@0.5 và mAP@0.5:0.95.",
            "(Nếu có) Bổ sung cơ sở lý thuyết của mô hình Baseline (SVM / Random Forest) và kỹ thuật giải thích AI (Grad-CAM).",
        ],
    )

    # -------------------------------------------------------------------------
    # CHƯƠNG 3: MÔ TẢ BÀI TOÁN VÀ DATASET
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "MÔ TẢ BÀI TOÁN VÀ DATASET", page_break=True)

    add_h2(doc, tracker, "Mô tả bài toán và đặc điểm ảnh đầu vào")
    add_body(
        doc,
        "Hệ thống giải quyết đồng thời hai bài toán thị giác máy tính trên ảnh kính hiển vi phết máu ngoại vi nhuộm Giemsa/Wright:",
    )
    add_bullet(
        doc,
        "Bài toán 1 – Phân loại 4 dòng Bạch cầu (Multi-class Classification): ",
        "Đầu vào là ảnh vi trường chứa tế bào bạch cầu (320 × 240 × 3, định dạng .jpeg). Đầu ra là nhãn phân loại thuộc 1 trong 4 lớp (EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL) kèm phân bố xác suất tin cậy. Về đặc điểm hình thái học: Lymphocyte có nhân tròn đặc kích thước nhỏ; Monocyte có kích thước lớn nhất với nhân hình hạt đậu/bầu dục; Neutrophil có nhân chia 3–5 thùy nối nhau bằng sợi mảnh; Eosinophil thường có nhân 2 thùy kèm bào tương giàu hạt thô màu đỏ-cam.",
    )
    add_bullet(
        doc,
        "Bài toán 2 – Phát hiện và Đếm tế bào máu (Object Detection & Counting): ",
        "Đầu vào là ảnh vi trường kính hiển vi hoàn chỉnh (640 × 480 × 3, định dạng .jpg). Đầu ra là danh sách tọa độ khung chữ nhật (Bounding Boxes), nhãn lớp thuộc 3 loại (RBC, WBC, Platelets), độ tin cậy và bảng tổng đếm số lượng từng loại tế bào trên vi trường.",
    )
    add_body(
        doc,
        "Qua khảo sát thực tế ảnh đầu vào (Mục 1.1), ba thách thức kỹ thuật nổi bật cần xử lý trong pipeline gồm: (1) Sự không đồng đều về ánh sáng đèn kính hiển vi và độ đậm thuốc nhuộm; (2) Sự xuất hiện của 4 góc tam giác đen tuyền (0, 0, 0) trên nhiều ảnh của bộ Kaggle do tác giả đã thực hiện phép xoay tăng cường sẵn — dễ gây lệch Histogram và tạo biên giả khi phân đoạn; (3) Hiện tượng tế bào dính chạm vào nhau và sự mất cân bằng sinh lý tự nhiên cực lớn giữa Hồng cầu (~85%) với Bạch cầu (~7.6%) và Tiểu cầu (~7.4%).",
    )

    add_h2(doc, tracker, "Bộ dữ liệu Module 1 – Blood Cell Images (Kaggle)")
    add_body(
        doc,
        "Bộ dữ liệu phục vụ bài toán phân loại 4 dòng bạch cầu được thu thập từ kho dữ liệu công khai Kaggle (paultimothymooney/blood-cells, thư mục dataset2-master) [3]. Toàn bộ bộ dữ liệu gồm 12.444 ảnh màu .jpeg có kích thước đồng nhất 320 × 240 pixels, phân bố cực kỳ cân bằng giữa 4 lớp bạch cầu (mỗi lớp chiếm xấp xỉ 25%). Nhãn lớp được tổ chức theo chuẩn ImageFolder (tên thư mục là tên nhãn).",
    )
    add_body(
        doc,
        "Chiến lược phân chia tập dữ liệu (Train / Validation / Test): Bộ Kaggle gốc đã tách cố định sẵn 2.487 ảnh (20%) làm tập TEST độc lập (lấy từ các tiêu bản tách biệt hoàn toàn). Để tránh tuyệt đối hiện tượng rò rỉ dữ liệu (Data Leakage) và đảm bảo tính đối sánh công bằng, nhóm giữ nguyên tập TEST gốc; đồng thời sử dụng hàm train_test_split với tham số chia phân tầng (stratify) và hạt giống cố định (random_state=42) để tách tập TRAIN gốc (9.957 ảnh) theo tỉ lệ 85% Train (8.463 ảnh) và 15% Validation (1.494 ảnh). Tính trên toàn bộ 12.444 ảnh, tỉ lệ phân chia là 68% Train – 12% Validation – 20% Test. Quy mô ~1.500 ảnh Validation (~375 ảnh/lớp) đảm bảo theo dõi Val Loss/Accuracy ổn định mà vẫn dành tối đa dữ liệu cho quá trình học đặc trưng.",
    )

    add_styled_table(
        doc,
        tracker,
        ["Loại tế bào bạch cầu", "Train (85% gốc)", "Validation (15% gốc)", "Test (Độc lập)", "Tổng cộng", "Tỉ lệ (%)"],
        [
            ["EOSINOPHIL", "2,122", "375", "623", "3,120", "25.07%"],
            ["LYMPHOCYTE", "2,111", "372", "620", "3,103", "24.94%"],
            ["MONOCYTE", "2,106", "372", "620", "3,098", "24.90%"],
            ["NEUTROPHIL", "2,124", "375", "624", "3,123", "25.10%"],
            ["Tổng cộng", "8,463", "1,494", "2,487", "12,444", "100.00%"],
        ],
        "Thống kê phân bố số lượng ảnh 4 dòng Bạch cầu trên bộ Blood Cell Images (Kaggle)",
        col_widths_inches=[1.70, 0.95, 1.05, 0.90, 0.85, 0.80],
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        bold_last_row=True,
    )

    add_figure(
        doc,
        tracker,
        fig_root / "01_eda" / "eda_class_distribution.png",
        "Biểu đồ phân bố số lượng ảnh theo lớp trên các tập Train / Validation / Test (Module 1)",
        width_inches=5.5,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "01_eda" / "eda_sample_grid.png",
        "Ảnh mẫu minh họa 4 dòng Bạch cầu trong bộ dữ liệu Blood Cell Images (thấy rõ đặc trưng nhân và 4 góc tam giác đen xoay)",
        width_inches=5.6,
    )

    add_h2(doc, tracker, "Bộ dữ liệu Module 2 – BCCD Dataset (GitHub chính chủ)")
    add_body(
        doc,
        "Trong quá trình kiểm định dữ liệu đầu vào, nhóm phát hiện thư mục phụ dataset-master/Annotations đi kèm trong gói Kaggle chỉ còn giữ lại nhãn RBC (3.854 nhãn) và bị thiếu hoàn toàn nhãn WBC và Platelets. Do đó, nhóm bổ sung trực tiếp bộ dữ liệu gốc chính chủ BCCD_Dataset từ GitHub (Shenggan/BCCD_Dataset) [4] — chính là nguồn gốc tạo ra bộ dữ liệu trên — gồm 364 ảnh kính hiển vi độ phân giải 640 × 480 pixels kèm 364 tệp nhãn XML chuẩn Pascal VOC chứa đầy đủ 4.886 đối tượng thuộc cả 3 lớp tế bào máu.",
    )
    add_body(
        doc,
        "Quy trình chuẩn hóa dữ liệu Detection (src/eda.py): Toàn bộ 364 ảnh được chia theo tỉ lệ 70% Train (254 ảnh) – 15% Validation (55 ảnh) – 15% Test (55 ảnh) với random_state=42. Mỗi nhãn hộp chữ nhật (*{x}_{min}, *{y}_{min}, *{x}_{max}, *{y}_{max}) trong XML được kiểm tra ngoại lệ (kẹp tọa độ vào [0, *{W}] × [0, *{H}] và loại bỏ khung suy biến có diện tích bằng 0), sau đó chuẩn hóa về định dạng YOLO (class_id, *{x}_{center}, *{y}_{center}, width, height) thuộc đoạn [0, 1] và xuất kèm tệp cấu hình data.yaml.",
    )

    add_styled_table(
        doc,
        tracker,
        ["Loại tế bào máu", "Train (254 ảnh)", "Validation (55 ảnh)", "Test (55 ảnh)", "Tổng số Boxes", "Tỉ lệ (%)"],
        [
            ["RBC (Hồng cầu)", "2,856", "668", "629", "4,153", "85.00%"],
            ["WBC (Bạch cầu)", "262", "57", "53", "372", "7.61%"],
            ["Platelets (Tiểu cầu)", "227", "61", "73", "361", "7.39%"],
            ["Tổng cộng", "3,345", "786", "755", "4,886", "100.00%"],
        ],
        "Thống kê phân bố số lượng đối tượng (Bounding Boxes) trên bộ BCCD Detection (GitHub)",
        col_widths_inches=[1.65, 0.95, 1.05, 0.90, 0.90, 0.80],
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        bold_last_row=True,
    )

    add_figure(
        doc,
        tracker,
        fig_root / "01_eda" / "eda_bccd_box_distribution.png",
        "Biểu đồ phân bố số lượng đối tượng RBC, WBC và Platelets trên bộ dữ liệu BCCD Detection",
        width_inches=5.4,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "01_eda" / "eda_bccd_samples.png",
        "Ảnh mẫu Ground-Truth trên bộ BCCD (Đỏ cam: RBC | Tím: WBC | Xanh lá: Platelets)",
        width_inches=5.6,
    )

    # -------------------------------------------------------------------------
    # CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ MÔ HÌNH
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "PHƯƠNG PHÁP ĐỀ XUẤT VÀ MÔ HÌNH", page_break=True)

    add_h2(doc, tracker, "Sơ đồ Pipeline tổng thể hệ thống")
    add_body(
        doc,
        "Dựa trên phân tích đặc điểm ảnh đầu vào ở Chương 3, hệ thống được thiết kế theo kiến trúc 2 nhánh (Dual-Mode Pipeline) kết hợp chặt chẽ giữa các thuật toán Xử lý ảnh truyền thống (nhằm làm sạch ảnh, tăng tương phản cục bộ, cô lập vùng quan tâm và cung cấp các ảnh trung gian minh bạch) với các mô hình Học sâu hiện đại để tối ưu độ chính xác nhận dạng và phát hiện. Sơ đồ tổng thể hệ thống được minh họa tại Hình 4.1.",
    )
    add_figure(
        doc,
        tracker,
        fig_root / "02_preprocessing" / "overall_pipeline_architecture.png",
        "Sơ đồ Pipeline tổng thể hệ thống phân tích, phân loại và phát hiện tế bào máu (2 Module)",
        width_inches=6.1,
    )

    add_h2(doc, tracker, "Tiền xử lý và Tăng cường ảnh (Module Tiền xử lý – Mục 1.2)")
    add_body(
        doc,
        "Module tiền xử lý (cài đặt tại src/preprocessing.py) thực hiện chuỗi 4 bước nhằm nâng cao chất lượng ảnh hiển vi trước khi đưa vào phân đoạn và huấn luyện:",
    )
    add_bullet(
        doc,
        "Bước 1 – Khử nhiễu bảo toàn biên bằng Bilateral Filter: ",
        "So sánh trực quan với Gaussian Blur (5 × 5) và Median Filter (5 × 5) (Hình 4.2) cho thấy Bilateral Filter (*{d} = 7, sigmaColor = 50, sigmaSpace = 50) khử sạch nhiễu hạt trên vùng nền huyết tương nhưng vẫn giữ nguyên độ sắc nét của màng nhân và các hạt đỏ-cam trong bào tương Eosinophil.",
    )
    add_bullet(
        doc,
        "Bước 2 – Cân bằng tương phản cục bộ CLAHE trên kênh L (CIE-Lab): ",
        "Ảnh sau khử nhiễu được chuyển từ BGR sang không gian màu CIE-Lab. Thuật toán CLAHE (clipLimit = 2.0, tileGridSize = (8, 8)) chỉ được áp dụng trên riêng kênh độ sáng *{L}, sau đó ghép lại với hai kênh sắc độ *{a}, *{b} nguyên bản và chuyển ngược về BGR. So sánh với Global HE kèm biểu đồ Histogram kênh *{L} (Hình 4.3) chứng minh CLAHE kéo giãn mượt mà phân bố mức sáng, làm nổi bật cấu trúc thùy nhân và hạt bào tương mà không gây tối bệt nhân hay nổ nhiễu nền.",
    )
    add_bullet(
        doc,
        "Bước 3 – Chuẩn hóa kích thước và phân bố pixel: ",
        "Sử dụng phép thu nhỏ cv2.resize với cờ nội suy cv2.INTER_AREA (chống hiện tượng răng cưa aliasing) về kích thước 224 × 224 và chuẩn hóa theo phân bố ImageNet (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).",
    )
    add_bullet(
        doc,
        "Bước 4 – Tăng cường dữ liệu (Data Augmentation) chuẩn Y khoa: ",
        "Áp dụng các phép biến đổi hình học bảo toàn bản chất sinh học gồm lật ngang (*{p} = 0.5), lật dọc (*{p} = 0.5), xoay ngẫu nhiên với chế độ biên phản chiếu BORDER_REFLECT_101 (tránh sinh thêm góc đen mới), phóng nhẹ và biến thiên độ sáng nhẹ (±12%), đồng thời hạn chế tối đa biến đổi sắc độ Hue để bảo toàn màu thuốc nhuộm (Hình 4.4).",
    )
    add_bullet(
        doc,
        "Lý do lựa chọn lọc Miền không gian thay vì Miền tần số (FFT): ",
        "Mặc dù phép lọc thông thấp/thông cao trên miền tần số (Fourier) là công cụ kinh điển trong xử lý ảnh, nhóm không tích hợp vào pipeline chính vì ba lý do thực nghiệm: (1) Với ảnh kích thước nhỏ (320 × 240) và kernel nhỏ (5 × 5 hoặc 7 × 7), lọc trực tiếp trên miền không gian nhanh hơn FFT 3–5 lần (lọc tần số chỉ vượt trội khi kernel ≥ 31 × 31); (2) Ảnh phết máu không tồn tại nhiễu tuần hoàn (periodic noise) đòi hỏi bộ lọc chặn dải (Notch Filter); và (3) Lọc thông thấp miền tần số mang tính tuyến tính nên làm mờ đồng đều cả viền nhân và hạt bào tương (Ideal LPF còn phát sinh hiệu ứng gợn sóng Ringing), kém hiệu quả hơn Bilateral Filter bảo toàn biên và CLAHE cục bộ trên kênh *{L}.",
    )

    add_figure(
        doc,
        tracker,
        fig_root / "02_preprocessing" / "preprocessing_filter_comparison.png",
        "So sánh trực quan các bộ lọc khử nhiễu (Gaussian, Median, Bilateral) và Bilateral + CLAHE trên ảnh Eosinophil",
        width_inches=6.0,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "02_preprocessing" / "preprocessing_clahe_histogram.png",
        "So sánh Ảnh gốc, Global HE và CLAHE (clipLimit=2.0) kèm biểu đồ Histogram kênh L (đã lọc góc đen xoay)",
        width_inches=5.8,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "02_preprocessing" / "preprocessing_augmentation_demo.png",
        "Minh họa các phép biến đổi hình học và Data Augmentation chuẩn Y khoa trên ảnh tế bào máu",
        width_inches=5.7,
    )

    add_h2(doc, tracker, "Phân đoạn nhân bạch cầu và Trích xuất đặc trưng (Mục 1.3)")
    add_body(
        doc,
        "Trong thực nghiệm ban đầu, nếu chỉ áp dụng phân ngưỡng Otsu trên riêng kênh *{S} (HSV), một số Hồng cầu có sắc đỏ-cam đậm và mép viền 4 góc tam giác đen xoay vẫn lọt vào mặt nạ nhị phân. Để giải quyết triệt để, nhóm thiết kế thuật toán Phân đoạn nhân bạch cầu lai ghép Hybrid HSV + LAB (cài đặt tại src/image_pipeline.py) với quy trình chi tiết trình bày trong khung Thuật toán 4.1:",
    )

    add_algorithm_box(
        doc,
        "THUẬT TOÁN 4.1: Phân đoạn nhân bạch cầu lai ghép (Hybrid HSV + LAB) và Cắt vùng quan tâm (ROI)",
        [
            ("Đầu vào: ", "Ảnh màu kính hiển vi *{I}_{BGR} (đã qua lọc Bilateral Filter và cân bằng CLAHE trên kênh *{L})."),
            ("Đầu ra: ", "Mặt nạ nhị phân sạch *{M}_{clean}, tập đường bao Contours, ảnh cắt vùng ROI và vector 346 đặc trưng."),
        ],
        [
            "1. Chuyển đổi không gian màu từ BGR sang HSV và CIE-Lab:",
            "   (H, S, V) <- BGR2HSV(I_BGR) ;   (L, a, b) <- BGR2LAB(I_BGR)",
            "2. Loại bỏ 4 góc tam giác đen tuyền và viền biên xoay giả bằng phép co hình thái học:",
            "   ValidMask <- Erode( (V > 35), Kernel_Ellipse(11 x 11) )",
            "3. Tạo bản đồ đặc trưng nhân màu tím-xanh (triệt tiêu hoàn toàn Hồng cầu có kênh b > 128):",
            "   BlueExcess <- Clip(128 - b, 0, 128) * 2.0",
            "   PurpleHue  <- 1  nếu (95 <= H <= 168)  ngược lại  0",
            "   PurpleMap  <- GaussianBlur( (0.55 * S + 0.45 * BlueExcess) * PurpleHue * ValidMask, 5 x 5 )",
            "4. Phân ngưỡng tự động Otsu kèm điều kiện chặn ngưỡng tối thiểu chống ngoại lệ ảnh rỗng:",
            "   (T_otsu, M_bin) <- OtsuThreshold(PurpleMap)",
            "   Nếu T_otsu < 30 thì M_bin <- BinaryThreshold(PurpleMap, T_min = 30)",
            "5. Làm sạch hình thái học (chạy Opening xóa đốm nhiễu nền trước, chạy Closing lấp lỗ rỗ nhân sau):",
            "   M_open <- Opening(M_bin, Ellipse 5 x 5) ;   M_clean <- Closing(M_open, Ellipse 11 x 11, iter = 2)",
            "6. Tách tế bào dính chạm bằng Biến đổi khoảng cách và giải thuật Marker-Controlled Watershed:",
            "   Dist <- DistanceTransform(M_clean) ;  SureFG <- (Dist > 0.45 * max(Dist)) ;  Watershed(I_BGR, Markers)",
            "7. Lọc Contours (Area ≥ 180 px), gom các thùy nhân Neutrophil nằm trong bán kính ≤ 75 px quanh nhân chính, mở rộng khung bao thêm 45% (pad_ratio = 0.45) để lấy trọn bào tương → cắt vùng ROI (fallback cắt tâm nếu rỗng).",
            "8. Trích xuất vector 346 đặc trưng cổ điển (5 Shape + 12 Color HSV/LAB + 5 GLCM + 324 HOG) phục vụ mô hình Baseline.",
        ],
    )

    add_body(
        doc,
        "Kết quả trực quan hóa 6 bước xử lý liên tiếp trên cả 4 dòng bạch cầu thật (Hình 4.5) chứng minh thuật toán Hybrid HSV+LAB loại bỏ sạch 100% Hồng cầu và 4 góc tam giác đen, đồng thời khoanh gọn chính xác cả nhân lẫn bào tương xung quanh tế bào bạch cầu.",
    )
    add_figure(
        doc,
        tracker,
        fig_root / "02_preprocessing" / "pipeline_steps_4_classes.png",
        "Minh họa 6 bước Pipeline xử lý ảnh truyền thống trên 4 dòng Bạch cầu thật (EOSINOPHIL, LYMPHOCYTE, MONOCYTE, NEUTROPHIL)",
        width_inches=6.1,
    )

    add_h2(doc, tracker, "Kiến trúc và Huấn luyện Mô hình Học sâu chính (Mục 1.3)")

    add_h3(doc, tracker, "Module 1 – Mô hình phân loại 4 dòng Bạch cầu (MobileNetV2 & ResNet50)")
    add_body(
        doc,
        "Nhóm triển khai chiến lược Transfer Learning bằng PyTorch trên GPU Google Colab (notebooks/train_wbc_classifier_colab.ipynb) cho hai kiến trúc MobileNetV2 và ResNet50 kế thừa trọng số ImageNet. Lớp phân loại cuối cùng (1.000 lớp) được thay thế bằng khối phân loại mới gồm lớp Dropout (0.30 với MobileNetV2 và 0.35 với ResNet50) kết hợp lớp tuyến tính đầu ra 4 lớp bạch cầu. Hàm mất mát sử dụng CrossEntropyLoss với Label Smoothing = 0.05 để tránh dự đoán quá tự tin và giảm overfitting; bộ tối ưu AdamW kết hợp lịch điều chỉnh tốc độ học CosineAnnealingLR và kỹ thuật tính toán lai Mixed Precision (FP16/FP32) nhằm tăng tốc huấn luyện.",
    )

    add_h3(doc, tracker, "Module 2 – Mô hình phát hiện và đếm tế bào máu (YOLOv8s)")
    add_body(
        doc,
        "Nhóm sử dụng phiên bản YOLOv8s (pre-trained COCO) huấn luyện trên bộ dữ liệu BCCD chuẩn YOLO (notebooks/train_bccd_yolov8_colab.ipynb). Do số lượng ảnh gốc hạn chế (364 ảnh), quá trình huấn luyện kích hoạt cơ chế Mosaic Augmentation mặc định cùng phép lật ngang/dọc (*{p} = 0.5), xoay ±15°, giữ biến thiên sắc độ màu rất nhỏ (hsv_h = 0.015) để bảo toàn màu thuốc nhuộm, và áp dụng Early Stopping (patience = 25) nhằm ngăn ngừa overfitting.",
    )

    add_h3(doc, tracker, "Phân tích lựa chọn định dạng ảnh đầu vào cho Học sâu và Xử lý ảnh cổ điển")
    add_body(
        doc,
        "Một nguyên tắc thiết kế quan trọng được rút ra từ thực nghiệm là không thể sử dụng cùng một dạng ảnh đầu vào cho cả nhánh Xử lý ảnh cổ điển (phân đoạn / Baseline) và nhánh Mạng nơ-ron tích chập (CNN):",
    )
    add_bullet(
        doc,
        "Không đưa ảnh nhị phân (Binary Mask) vào CNN: ",
        "Mặc dù ảnh nhị phân loại bỏ hoàn toàn nền huyết tương và Hồng cầu, nhưng nó cũng xóa sạch 100% thông tin màu sắc thuốc nhuộm và kết cấu hạt bào tương (đặc biệt là hạt thô màu đỏ-cam của Eosinophil và cấu trúc chất nhiễm sắc trong nhân). Nếu chỉ dùng ảnh nhị phân, hai dòng Eosinophil và Neutrophil (đều có nhân chia thùy) sẽ trở nên gần như bất khả phân biệt. Do đó, ảnh nhị phân chỉ đóng vai trò mặt nạ định vị tâm tế bào (ROI) và tính toán đặc trưng hình thái học cho mô hình Baseline.",
    )
    add_bullet(
        doc,
        "Tách riêng bộ lọc Bilateral giữa nhánh Phân đoạn và nhánh CNN: ",
        "Trên ảnh độ phân giải 320 × 240, các hạt bào tương đặc hiệu chỉ có kích thước khoảng 2–3 pixels. Bộ lọc Bilateral rất hiệu quả để làm sạch nhiễu nền cho nhánh phân đoạn Otsu/Morphology, nhưng nếu áp dụng trực tiếp lên ảnh màu đưa vào CNN sẽ làm trơn mịn và suy giảm vi kết cấu hạt. Vì vậy, nhánh đầu vào cải tiến cho CNN tách thành hai luồng: sử dụng Bilateral + Hybrid HSV+LAB để tìm chính xác tâm cụm thùy nhân (gom thùy trong bán kính 75 px), sau đó cắt khung vuông cố định 224 × 224 pixels (khớp 1:1 đầu vào ResNet50/MobileNetV2, không phóng đại gây mờ, giữ trọn ngữ cảnh Hồng cầu tham chiếu) trực tiếp trên ảnh màu tăng cường nhẹ bằng Light CLAHE (clipLimit = 1.5).",
    )
    add_bullet(
        doc,
        "Giải thích sự chênh lệch nhỏ (~1%) giữa ảnh Raw và ảnh tiền xử lý trên tập Test sạch: ",
        "Do tập Test của bộ Kaggle (2.487 ảnh) được nhân bản xoay khoảng 25 lần từ xấp xỉ 100 tế bào gốc, mức chênh lệch ~1% (~25 ảnh) trên ảnh sạch thực chất chỉ tương đương sự thay đổi dự đoán trên đúng 1 tế bào gốc. Trong khi CNN sâu đã tự học được khả năng lọc nền ở điều kiện ánh sáng chuẩn, giá trị cốt lõi của tiền xử lý CLAHE + ROI thể hiện rõ rệt ở ba phương diện: nâng độ chính xác của mô hình cổ điển (Baseline) lên gần 30%, tăng mạnh độ bền vững trong điều kiện ảnh thiếu sáng/tương phản kém, và cho phép kết hợp với nhánh Raw theo cơ chế Dual-View Ensemble.",
    )

    add_styled_table(
        doc,
        tracker,
        ["Tham số cấu hình", "Module 1 – MobileNetV2", "Module 1 – ResNet50", "Module 2 – YOLOv8s"],
        [
            ["Nhiệm vụ", "Classification (4 lớp WBC)", "Classification (4 lớp WBC)", "Detection (RBC, WBC, Platelets)"],
            ["Kích thước đầu vào", "224 × 224 × 3 (Raw / Crop 224)", "224 × 224 × 3 (Raw / Crop 224)", "640 × 640 × 3 (Letterbox)"],
            ["Trọng số khởi tạo", "ImageNet1K_V1", "ImageNet1K_V2", "COCO Pre-trained (yolov8s.pt)"],
            ["Optimizer & LR", "AdamW (lr = 3e-4, wd = 2e-4)", "AdamW (lr = 2e-4, wd = 2e-4)", "Auto SGD/AdamW (Ultralytics)"],
            ["LR Scheduler / Stop", "CosineAnnealingLR (min val_loss)", "CosineAnnealingLR (min val_loss)", "Cosine LR + Patience = 20"],
            ["Batch size / Epochs", "64 / 18 epochs (+ TTA)", "64 / 18 epochs (+ TTA)", "16 / 80 epochs"],
            ["Hàm mất mát (Loss)", "CrossEntropy (smooth=0.08)", "CrossEntropy (smooth=0.08)", "Box (CIoU) + Cls (BCE) + DFL"],
        ],
        "Tổng hợp cấu hình siêu tham số huấn luyện cho các mô hình Học sâu chính (Mục 1.3)",
        col_widths_inches=[1.40, 1.55, 1.55, 1.75],
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        bold_last_row=False,
    )

    add_h2(doc, tracker, "Đề xuất cải tiến so với phương pháp gốc (Mục 1.4)")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 1.4 điền nội dung tại đây",
        [
            "Trình bày chi tiết đề xuất cải tiến so với mô hình gốc (ví dụ: Fixed-Scale Centered ROI 160×160 bảo toàn tỉ lệ kích thước với Hồng cầu, Test-Time Augmentation, tích hợp Attention hoặc trực quan hóa giải thích AI bằng Grad-CAM).",
            "Nêu rõ nguyên lý, kiến trúc sửa đổi và lý do kỳ vọng cải tiến mang lại hiệu quả cao hơn.",
        ],
    )

    # -------------------------------------------------------------------------
    # CHƯƠNG 5: THỰC NGHIỆM – KẾT QUẢ – SO SÁNH
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "THỰC NGHIỆM – KẾT QUẢ – SO SÁNH", page_break=True)

    add_h2(doc, tracker, "Môi trường thực nghiệm")
    add_body(
        doc,
        "Các bước tiền xử lý ảnh, khảo sát dữ liệu (EDA), phân đoạn cổ điển và kiểm thử ứng dụng được triển khai trên máy trạm cá nhân (Python 3.12, OpenCV, Scikit-image, Scikit-learn, PyTorch, RAM 16 GB). Quá trình huấn luyện các mô hình Học sâu (MobileNetV2, ResNet50, YOLOv8s) được thực hiện trên môi trường GPU Google Colab.",
    )

    add_h2(doc, tracker, "Kết quả huấn luyện các mô hình chính (Tham khảo từ Mục 1.3 – Cập nhật tại Mục 2.2)")
    add_body(
        doc,
        "[Ghi chú nhóm: Dưới đây là các biểu đồ và kết quả chạy thử nghiệm ban đầu của 2 mô hình chính thuộc Mục 1.3. Thành viên phụ trách Mục 2.2 – 2.5 sẽ cập nhật số liệu chính thức, bổ sung bảng so sánh đầy đủ với Baseline và mô hình Cải tiến].",
    )
    add_figure(
        doc,
        tracker,
        fig_root / "03_classification" / "resnet50_training_curves.png",
        "Đường cong Loss và Accuracy trong quá trình huấn luyện ResNet50 (Module 1 – Tham khảo ban đầu)",
        width_inches=5.6,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "03_classification" / "resnet50_confusion_matrix.png",
        "Ma trận nhầm lẫn của ResNet50 trên tập Test độc lập 2.487 ảnh (Module 1 – Tham khảo ban đầu)",
        width_inches=4.8,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "04_detection_yolo" / "yolo_training_results.png",
        "Quá trình hội tụ 3 hàm Loss và các chỉ số Precision, Recall, mAP của YOLOv8s (Module 2)",
        width_inches=5.8,
    )
    add_figure(
        doc,
        tracker,
        fig_root / "04_detection_yolo" / "yolo_confusion_matrix_normalized.png",
        "Ma trận nhầm lẫn chuẩn hóa của YOLOv8s trên tập BCCD (RBC: 99%, WBC: 100%, Platelets: 98%)",
        width_inches=4.8,
    )

    add_h2(doc, tracker, "So sánh với phương pháp tham chiếu Baseline và Mô hình cải tiến (Mục 2.4)")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 2.2 & 2.4 điền nội dung tại đây",
        [
            "Chèn bảng so sánh định lượng đầy đủ (Accuracy, Precision, Recall, Macro-F1, tốc độ FPS) giữa: Baseline (SVM / Random Forest trên 346 đặc trưng cổ điển) vs MobileNetV2 vs ResNet50 vs Mô hình Cải tiến.",
            "Chèn bảng so sánh hiệu quả giữa ảnh gốc thô (Raw) và ảnh có tiền xử lý (CLAHE / ROI).",
            "Chèn bảng kết quả chi tiết Module 2 (mAP@0.5, mAP@0.5:0.95, Precision, Recall, IoU cho từng lớp RBC, WBC, Platelets).",
        ],
    )

    add_h2(doc, tracker, "Phân tích trường hợp đúng/sai – Failure Analysis (Mục 2.3)")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 2.3 điền nội dung tại đây",
        [
            "Minh họa hình ảnh các trường hợp dự đoán đúng tiêu biểu (kèm bản đồ nhiệt Grad-CAM nếu có).",
            "Minh họa các trường hợp dự đoán sai điển hình (đặc biệt sự nhầm lẫn giữa Eosinophil – Neutrophil và Monocyte – Neutrophil) và phân tích nguyên nhân kỹ thuật + y sinh học.",
        ],
    )

    add_h2(doc, tracker, "Đánh giá độ bền vững và Thí nghiệm loại bỏ thành phần – Ablation Study (Mục 2.5)")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 2.5 điền nội dung tại đây",
        [
            "Thử nghiệm độ bền vững của mô hình khi ảnh đầu vào bị làm mờ (Gaussian Blur), giảm độ sáng (Low Light), thêm nhiễu (Gaussian / Salt & Pepper Noise).",
            "Lập bảng Ablation Study đánh giá đóng góp của từng thành phần trong pipeline (Không CLAHE vs Có CLAHE, Raw vs ROI-Crop...).",
        ],
    )

    # -------------------------------------------------------------------------
    # CHƯƠNG 6: DEMO ỨNG DỤNG
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "DEMO ỨNG DỤNG", page_break=True)

    add_h2(doc, tracker, "Mô tả hệ thống và công nghệ triển khai")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 1.5 điền nội dung tại đây",
        [
            "Mô tả framework sử dụng (Streamlit / Gradio / Flask / PyQt) và cách tích hợp 2 Module (Phân loại 4 dòng Bạch cầu + Phát hiện & Đếm RBC/WBC/Platelets).",
            "Mô tả luồng dữ liệu đầu vào (chọn ảnh từ máy / camera) → chạy pipeline → hiển thị ảnh trung gian và kết quả dự đoán.",
        ],
    )

    add_h2(doc, tracker, "Giao diện và minh họa các bước xử lý trung gian")
    add_todo_box(
        doc,
        "Thành viên phụ trách Mục 1.5 điền nội dung tại đây",
        [
            "Chụp màn hình giao diện ứng dụng ở Chế độ 1 (hiển thị rõ: Ảnh gốc → Ảnh CLAHE → Mặt nạ Otsu/Morphology → Vùng ROI → Grad-CAM → Nhãn & xác suất).",
            "Chụp màn hình giao diện ứng dụng ở Chế độ 2 (hiển thị khung Bounding Box 3 màu và bảng đếm số lượng RBC, WBC, Platelets).",
        ],
    )

    # -------------------------------------------------------------------------
    # CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
    # -------------------------------------------------------------------------
    add_chapter_h1(doc, tracker, "KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", page_break=True)

    add_h2(doc, tracker, "Kết luận")
    add_body(
        doc,
        "Thông qua quá trình nghiên cứu và triển khai, đồ án đã xây dựng thành công khung hệ thống 2 Module cho bài toán phân tích, phân loại và phát hiện tế bào máu từ ảnh kính hiển vi. Cụ thể, phần nền tảng dữ liệu và xử lý ảnh đã đạt được các kết quả nổi bật: (1) Chuẩn hóa đồng bộ hai bộ dữ liệu chuẩn quốc tế cùng gốc BCCD với 12.444 ảnh phân loại 4 dòng bạch cầu và 364 ảnh (4.886 đối tượng) phát hiện RBC/WBC/Platelets; (2) Thiết kế thành công chuỗi tiền xử lý Bilateral Filter kết hợp CLAHE trên kênh *{L} (CIE-Lab) và thuật toán phân đoạn lai ghép Hybrid HSV+LAB giúp loại bỏ triệt để nhiễu nền, Hồng cầu và 4 góc tam giác đen xoay; (3) Triển khai thành công các mô hình Học sâu chính (MobileNetV2, ResNet50 và YOLOv8s) làm nền tảng cho các bước cải tiến và đánh giá chuyên sâu.",
    )
    add_todo_box(
        doc,
        "2 thành viên còn lại bổ sung tóm tắt kết quả thực nghiệm (2.2–2.5) và ứng dụng Demo (1.5) vào đây",
        [
            "Bổ sung con số tổng kết độ chính xác cuối cùng của mô hình Cải tiến so với Baseline và kết quả Demo thực tế.",
        ],
    )

    add_h2(doc, tracker, "Hạn chế và hướng phát triển")
    add_body(
        doc,
        "Bên cạnh các kết quả đạt được, hệ thống vẫn còn một số hạn chế gắn liền với dữ liệu: bộ BCCD Detection có số lượng ảnh gốc tương đối nhỏ (364 ảnh) và mất cân bằng sinh lý mạnh giữa Hồng cầu và Tiểu cầu; bộ Kaggle Classification được nhân bản xoay từ số lượng tiêu bản gốc hữu hạn nên vẫn tồn tại một số mẫu nhiễu nhãn hoặc hình thái trung gian. Trong tương lai, nhóm định hướng mở rộng nghiên cứu theo ba hướng chính: (1) Bổ sung thêm lớp Basophil và mở rộng sang nhận dạng tế bào máu bệnh lý (sốt rét Malaria, bệnh bạch cầu cấp Leukemia ALL-IDB); (2) Áp dụng kỹ thuật chuẩn hóa màu nhuộm (Stain Normalization) để tăng khả năng tổng quát hóa trên ảnh từ nhiều bệnh viện khác nhau; (3) Tối ưu hóa mô hình (ONNX / TensorRT) để triển khai trực tiếp trên thiết bị kính hiển vi kỹ thuật số nhúng.",
    )

    # -------------------------------------------------------------------------
    # TÀI LIỆU THAM KHẢO (CHUẨN IEEE, HANGING INDENT + ITALIC TÊN SÁCH/TẠP CHÍ)
    # -------------------------------------------------------------------------
    add_unnumbered_h1(doc, tracker, "TÀI LIỆU THAM KHẢO", page_break=True)

    ieee_refs = [
        (1, [("B. J. Bain, ", False), ("Blood Cells: A Practical Guide", True), (", 5th ed. Chichester, UK: Wiley-Blackwell, 2015.", False)]),
        (2, [("G. Liang, H. Hong, W. Xie, and L. Zheng, “Combining Convolutional Neural Network With Recursive Neural Network for Blood Cell Image Classification,” ", False), ("IEEE Access", True), (", vol. 6, pp. 36188–36197, 2018.", False)]),
        (3, [("P. Mooney, “Blood Cell Images Dataset,” ", False), ("Kaggle", True), (", 2018. [Online]. Available: https://www.kaggle.com/datasets/paultimothymooney/blood-cells", False)]),
        (4, [("Shenggan, “BCCD Dataset (Blood Cell Count and Detection),” ", False), ("GitHub Repository", True), (", 2017. [Online]. Available: https://github.com/Shenggan/BCCD_Dataset", False)]),
        (5, [("R. C. Gonzalez and R. E. Woods, ", False), ("Digital Image Processing", True), (", 4th ed. New York, NY, USA: Pearson, 2018.", False)]),
        (6, [("C. Tomasi and R. Manduchi, “Bilateral Filtering for Gray and Color Images,” in ", False), ("Proc. 6th Int. Conf. Computer Vision (ICCV)", True), (", Bombay, India, 1998, pp. 839–846.", False)]),
        (7, [("K. Zuiderveld, “Contrast Limited Adaptive Histogram Equalization,” in ", False), ("Graphics Gems IV", True), (", P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.", False)]),
        (8, [("N. Otsu, “A Threshold Selection Method from Gray-Level Histograms,” ", False), ("IEEE Trans. Syst., Man, Cybern.", True), (", vol. 9, no. 1, pp. 62–66, Jan. 1979.", False)]),
        (9, [("R. M. Haralick, K. Shanmugam, and I. Dinstein, “Textural Features for Image Classification,” ", False), ("IEEE Trans. Syst., Man, Cybern.", True), (", vol. SMC-3, no. 6, pp. 610–621, Nov. 1973.", False)]),
        (10, [("N. Dalal and B. Triggs, “Histograms of Oriented Gradients for Human Detection,” in ", False), ("Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)", True), (", San Diego, CA, USA, 2005, pp. 886–893.", False)]),
        (11, [("M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” in ", False), ("Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)", True), (", Salt Lake City, UT, USA, 2018, pp. 4510–4520.", False)]),
        (12, [("K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in ", False), ("Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)", True), (", Las Vegas, NV, USA, 2016, pp. 770–778.", False)]),
        (13, [("G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLOv8,” ", False), ("GitHub Repository", True), (", 2023. [Online]. Available: https://github.com/ultralytics/ultralytics", False)]),
        (14, [("R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” in ", False), ("Proc. IEEE Int. Conf. Computer Vision (ICCV)", True), (", Venice, Italy, 2017, pp. 618–626.", False)]),
        (15, [("G. Bradski, “The OpenCV Library,” ", False), ("Dr. Dobb’s Journal of Software Tools", True), (", vol. 25, no. 11, pp. 120–123, 2000.", False)]),
    ]
    for r_num, r_parts in ieee_refs:
        add_ieee_reference(doc, r_num, r_parts)

    # Đổ dữ liệu Mục lục, Danh mục Hình ảnh, Danh mục Bảng
    populate_toc_tof_tot(doc, front_entries, tracker, page_lookup)
    enable_update_fields_on_open(doc)

    doc.save(str(output_path))
    return front_entries, tracker


def extract_real_page_numbers(docx_path: Path, front_entries, tracker: ReportTracker) -> dict[str, str]:
    """
    Dùng LibreOffice + pdftotext trích xuất chính xác số trang hiển thị ở chân trang
    (i, ii, iii... ở Front Matter và 1, 2, 3... ở Nội dung chính) cho từng đề mục, hình ảnh, bảng biểu.
    """
    lo_bin = shutil.which("libreoffice") or shutil.which("soffice")
    pdftotext_bin = shutil.which("pdftotext")
    if not lo_bin or not pdftotext_bin:
        return {}

    page_lookup: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        subprocess.run(
            [lo_bin, "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(docx_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pdf_path = tmp / (docx_path.stem + ".pdf")
        txt_out = subprocess.check_output([pdftotext_bin, str(pdf_path), "-"]).decode("utf-8", errors="ignore")
        raw_pages = txt_out.split("\x0c")
        if raw_pages and not raw_pages[-1].strip():
            raw_pages.pop()

        # Tách danh sách (footer_page_label, normalized_page_text)
        parsed_pages = []
        body_start_pdf_idx = None
        for idx, pg_text in enumerate(raw_pages):
            lines = [ln.strip() for ln in pg_text.splitlines() if ln.strip()]
            footer_lbl = lines[-1] if lines else ""
            norm_txt = re.sub(r"\s+", " ", pg_text)
            if "CHƯƠNG 1:" in norm_txt and "1.1 Đặt vấn đề" in norm_txt and "MỤC LỤC" not in norm_txt:
                body_start_pdf_idx = idx
            parsed_pages.append((idx, footer_lbl, norm_txt))

        if body_start_pdf_idx is None:
            body_start_pdf_idx = 8

        # 1. Tra số trang La Mã cho Front Matter (từ trang PDF 1 đến trước body_start_pdf_idx)
        roman_vals = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]
        for _, title, bm, key in front_entries:
            for idx in range(1, body_start_pdf_idx):
                _, flbl, ntxt = parsed_pages[idx]
                # Không bắt nhầm dòng nằm bên trong trang MỤC LỤC (trừ chính tiêu đề MỤC LỤC)
                if title != "MỤC LỤC" and "MỤC LỤC" in ntxt and "CHƯƠNG 1:" in ntxt:
                    continue
                if key in ntxt:
                    lbl = flbl if flbl in roman_vals else roman_vals[idx - 1]
                    page_lookup[bm] = lbl
                    break

        # 2. Tra số trang Ả Rập cho toàn bộ Chương / Đề mục / Hình / Bảng (từ body_start_pdf_idx trở đi)
        body_targets = (
            [(bm, key) for (_, _, bm, key) in tracker.toc_entries]
            + [(bm, key) for (_, _, bm, key) in tracker.fig_entries]
            + [(bm, key) for (_, _, bm, key) in tracker.tbl_entries]
        )
        for bm, key in body_targets:
            norm_key = re.sub(r"\s+", " ", key).strip()
            for idx in range(body_start_pdf_idx, len(parsed_pages)):
                _, flbl, ntxt = parsed_pages[idx]
                if norm_key in ntxt:
                    arab_num = str(idx - body_start_pdf_idx + 1)
                    lbl = flbl if flbl.isdigit() else arab_num
                    page_lookup[bm] = lbl
                    break

    return page_lookup


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    template_path = project_root / "docs" / "baocaochoTruong" / "12_FinalProjectReport.docx"
    output_path = project_root / "docs" / "BaoCao_DoAn_XuLyAnhSo.docx"
    fig_root = project_root / "outputs" / "figures"

    # Pass 1: Xuất bản nháp để đo chính xác số trang thực tế sau dàn trang
    front_entries, tracker = build_docx_once(template_path, fig_root, output_path, page_lookup={})

    # Trích xuất số trang thật từ PDF render
    real_pages = extract_real_page_numbers(output_path, front_entries, tracker)

    # Pass 2: Ghi lại file .docx thuần chuẩn Microsoft Word OOXML với số trang chính xác 100%
    if real_pages:
        build_docx_once(template_path, fig_root, output_path, page_lookup=real_pages)
        # Kiểm tra lần cuối nếu độ dài TOC thay đổi số trang thì đồng bộ thêm 1 vòng ổn định
        real_pages_2 = extract_real_page_numbers(output_path, front_entries, tracker)
        if real_pages_2 and real_pages_2 != real_pages:
            build_docx_once(template_path, fig_root, output_path, page_lookup=real_pages_2)

    print(f"Đã xuất thành công Báo cáo chuẩn format Word học thuật tại: {output_path}")


if __name__ == "__main__":
    main()
