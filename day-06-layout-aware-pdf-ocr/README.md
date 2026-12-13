# Day 06 — Production RAG: Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR)

Garbage parsing equals garbage RAG. Corporate PDFs contain multi-column layouts, merged table cells, and scanned charts. Naive `pypdf.extract_text()` reads blindly left-to-right across columns, breaks row-to-header structure, and drops scanned image pages before chunking even begins.

## Key Engineering Takeaways

1. **Layout Bounding Boxes & Reading Order**
   - Detect structural bounding boxes (`heading`, `col_1`, `col_2`, `table`, `figure`) before extraction so multi-column text never bleeds horizontally.
2. **Structured Table Export**
   - Preserve merged cells and header-to-value alignment by exporting financial tables cleanly into **Markdown** or **HTML**.
3. **Smart OCR & Vision Model Fallback**
   - When a page has zero native text or contains complex charts/diagrams, bypass blind text extraction and route to **OCR / Vision LLMs (VLM)** so zero rows or metrics are lost.

## Run the Demo

```bash
python day-06-layout-aware-pdf-ocr/pdf_parsing_comparison.py
```

## Next Episode

- **Day 07:** Embeddings Under the Hood: Dimensions, Cosine vs Dot & Domain Mismatch
