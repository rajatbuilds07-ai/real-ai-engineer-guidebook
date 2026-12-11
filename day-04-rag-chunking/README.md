# Day 04 – Production RAG: Why Naive Chunking Breaks Retrieval

Most RAG tutorials use fixed-size chunking (`chunk_size=500`), which blindly slices through sentences and detaches table headers from their rows. When the retriever pulls half a fact, the LLM hallucinates the rest.

## Key Engineering Takeaways

1. **Structure-Aware Recursive Splitting**
   - Split by headings → paragraphs → sentences, never blindly by character count.
2. **Smart Overlap (10–20%)**
   - Preserve boundary context between adjacent chunks so meaning doesn't drop.
3. **Parent-Child (Small-to-Big) Chunking**
   - Embed small child chunks for sharp search accuracy, but pass the full parent section to the LLM so it has complete context.

## Run the Demo

```bash
python day-04-rag-chunking/day4_chunking.py
