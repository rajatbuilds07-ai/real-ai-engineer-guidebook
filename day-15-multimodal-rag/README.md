# Day 15 — Multi-Modal RAG: Charts, Slide Decks & Scanned Receipts

Around **40% of corporate knowledge** inside financial PDFs, slide decks, and scanned receipts lives inside bar charts, architecture arrows, and visual layouts. Text-only parsers and basic OCR strip out trend lines, column alignment, and footnotes—causing RAG retrievers to return empty-handed or miss critical numbers.

## Key Engineering Takeaways

1. **Text Extractors Are Blind to Visual Trends:** Basic OCR turns a revenue chart or architecture diagram into fragmented labels (`"Q3 Performance Review. See chart below..."`), losing bar heights, directional arrows, and chart footnotes.
2. **Pattern 1 — VLM Structured Visual Indexing:** At ingestion time, pass each detected chart, slide, or receipt image through a Vision Language Model (VLM) to generate a structured text summary + extracted numbers and bind the exact `page_id` / `image_id` in your index.
3. **Pattern 2 — Attach the Original Cropped Page Image:** Do not rely on the text summary alone at generation time—fetch the linked `image_id` crop and pass it to your multimodal LLM so the final answer verifies visual evidence directly.

## Run the Demo

```bash
python day-15-multimodal-rag/multimodal_index_pattern.py
```

## Next Episode

* **Day 16:** GraphRAG vs Vector RAG: Solving Multi-Hop Relationship Queries (`day-16-graph-rag-vs-vector/`)
