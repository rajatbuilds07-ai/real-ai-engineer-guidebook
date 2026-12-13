"""
Day 06: Production RAG — Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR)
Run from repo root: python day-06-layout-aware-pdf-ocr/pdf_parsing_comparison.py
(Zero external dependencies — standard library only)
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PdfBlock:
    block_id: str
    page: int
    x0: int
    y0: int
    x1: int
    y1: int
    kind: str  # "heading" | "col_1" | "col_2" | "table_cell" | "scanned_image"
    native_text: str
    ocr_or_vlm_payload: str = ""
    row_col: tuple[int, int] | None = None


CORPORATE_PDF_PAGE: list[PdfBlock] = [
    PdfBlock("B1", 1, 40, 40, 560, 80, "heading", "Q4 FY25 Financial Results"),
    # Two-column layout sitting on matching Y coordinates: blind L->R read fuses Col 1 + Col 2
    PdfBlock("B2", 1, 40, 110, 280, 145, "col_1", "North America Q4 revenue"),
    PdfBlock("B3", 1, 310, 110, 560, 145, "col_2", "legacy baseline $1.2M;"),
    PdfBlock("B4", 1, 40, 155, 280, 190, "col_1", "reached $8.4M (+42% YoY)."),
    PdfBlock("B5", 1, 310, 155, 560, 190, "col_2", "supply chain lag cut margin 3%."),
    # Merged/split financial table (naive text dump drops grid structure)
    PdfBlock("B6", 1, 40, 230, 190, 260, "table_cell", "Region", row_col=(0, 0)),
    PdfBlock("B7", 1, 200, 230, 350, 260, "table_cell", "Revenue", row_col=(0, 1)),
    PdfBlock("B8", 1, 360, 230, 520, 260, "table_cell", "YoY Growth", row_col=(0, 2)),
    PdfBlock("B9", 1, 40, 265, 190, 295, "table_cell", "North America", row_col=(1, 0)),
    PdfBlock("B10", 1, 200, 265, 350, 295, "table_cell", "$8.4M", row_col=(1, 1)),
    PdfBlock("B11", 1, 360, 265, 520, 295, "table_cell", "+42.0%", row_col=(1, 2)),
    # Scanned chart / PNG snapshot (0 native text characters!)
    PdfBlock(
        "B12",
        1,
        40,
        330,
        560,
        460,
        "scanned_image",
        native_text="",
        ocr_or_vlm_payload="[OCR+VLM] Europe (EU) Chart: $3.1M (+14.5% YoY) | Margin: 31.2%",
    ),
]


def naive_pypdf_extract(blocks: list[PdfBlock]) -> str:
    """Simulates blind left-to-right text extraction sorted strictly by Y band then X."""
    by_y: dict[int, list[PdfBlock]] = {}
    for b in blocks:
        if not b.native_text:
            continue  # Raster scanned images/charts silently dropped!
        by_y.setdefault(b.y0, []).append(b)

    lines: list[str] = []
    for y in sorted(by_y):
        row = sorted(by_y[y], key=lambda blk: blk.x0)
        lines.append(" ".join(blk.native_text for blk in row))
    return "\n".join(lines)


def ocr_vision_fallback(block: PdfBlock) -> str:
    """Routes scanned images & complex charts through OCR / Vision LLM instead of extract_text()."""
    if block.native_text.strip():
        return block.native_text.strip()
    return block.ocr_or_vlm_payload


def blocks_to_markdown_table(table_blocks: list[PdfBlock]) -> str:
    grid: dict[int, dict[int, str]] = {}
    for b in table_blocks:
        if b.row_col is not None:
            r, c = b.row_col
            grid.setdefault(r, {})[c] = b.native_text
    if not grid:
        return ""
    n_cols = max(max(cols.keys()) for cols in grid.values()) + 1
    rows_md: list[str] = []
    for idx, r in enumerate(sorted(grid)):
        vals = [grid[r].get(c, "") for c in range(n_cols)]
        rows_md.append("| " + " | ".join(vals) + " |")
        if idx == 0:
            rows_md.append("| " + " | ".join(["---"] * n_cols) + " |")
    return "\n".join(rows_md)


def layout_aware_parse(blocks: list[PdfBlock]) -> str:
    """Detects bounding-box reading order, keeps columns separated, exports tables & triggers OCR/VLM."""
    headings = sorted([b for b in blocks if b.kind == "heading"], key=lambda b: b.y0)
    col_1 = sorted([b for b in blocks if b.kind == "col_1"], key=lambda b: b.y0)
    col_2 = sorted([b for b in blocks if b.kind == "col_2"], key=lambda b: b.y0)
    table_cells = [b for b in blocks if b.kind == "table_cell"]
    visuals = sorted([b for b in blocks if b.kind == "scanned_image"], key=lambda b: b.y0)

    sections: list[str] = []
    for h in headings:
        sections.append(f"## {h.native_text}")
    if col_1:
        sections.append("### Section 1 (Left Column)\n" + " ".join(b.native_text for b in col_1))
    if col_2:
        sections.append("### Section 2 (Right Column)\n" + " ".join(b.native_text for b in col_2))
    if table_cells:
        sections.append("### Financial Table\n" + blocks_to_markdown_table(table_cells))
    if visuals:
        recovered = [ocr_vision_fallback(v) for v in visuals]
        sections.append("### Scanned Charts & Figures (OCR/VLM)\n" + "\n".join(recovered))
    return "\n\n".join(sections)


def simulated_rag_revenue_answer(parsed_text: str) -> str:
    """Extracts the first North America Q4 revenue match from ingested chunk text."""
    m = re.search(r"North America[^$\n]{0,45}(\$\d+(?:\.\d+)?M)", parsed_text)
    return m.group(1) if m else "NOT FOUND"


if __name__ == "__main__":
    print("=" * 68)
    print("DAY 06: NAIVE PYPDF vs LAYOUT-AWARE PARSING + OCR/VISION FALLBACK")
    print("=" * 68)

    naive_text = naive_pypdf_extract(CORPORATE_PDF_PAGE)
    print("\n1. NAIVE PYPDF OUTPUT (Columns mixed + Scanned PNG dropped):")
    print("-" * 68)
    print(naive_text)
    naive_ans = simulated_rag_revenue_answer(naive_text)
    print(f"\n   -> RAG Answer (Naive): North America Q4 Revenue = {naive_ans}  [BUG: Read baseline across column!]")

    clean_md = layout_aware_parse(CORPORATE_PDF_PAGE)
    print("\n2. PRODUCTION LAYOUT + OCR/VLM OUTPUT (Clean Markdown):")
    print("-" * 68)
    print(clean_md)
    clean_ans = simulated_rag_revenue_answer(clean_md)
    print(f"\n   -> RAG Answer (Layout+OCR): North America Q4 Revenue = {clean_ans}  [VERIFIED]")
