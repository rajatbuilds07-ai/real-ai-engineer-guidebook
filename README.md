# The Real AI Engineer Guidebook (Zero Hype, Just Production)

A structured, episode-by-episode engineering playbook covering how production AI systems are actually built, tested, and shipped.

📄 **[Download the 2026 Production AI Engineer Roadmap (PDF)](./roadmap/ai_engineer_roadmap_2026.pdf)**

## Episode Index

| Day | Topic | Notes & Code |
| :--- | :--- | :--- |
| **Day 01** | The 4-Layer AI Engineer Stack (Orientation) | [View Notes](./day-01-roadmap/) |
| **Day 02** | Why Raw LLM Output Breaks in Production (Tokens, Context & Raw Text) | [Notes & Demo Code](./day-02-tokens-context-raw-output/) |
| **Day 03** | Controlling Context & Enforcing Structured Outputs (Pydantic & Retry Loops) | [Notes & Demo Code](./day-03-context-and-structured-outputs/) |
| **Day 04** | Production RAG: Why Naive Chunking Breaks Retrieval (Recursive & Parent-Child) | [Notes & Demo Code](./day-04-rag-chunking/) |
| **Day 05** | Production RAG: Hybrid Search (BM25 + Vectors + RRF) & Reranking | [Notes & Demo Code](./day-05-hybrid-search-reranking/) |
| **Day 06** | Production RAG: Why Naive PyPDF Fails on Corporate PDFs (Layout-Aware Parsing & OCR) | [Notes & Demo Code](./day-06-layout-aware-pdf-ocr/) |
| **Day 07** | Production RAG: Embeddings Under the Hood (Dimensions, Cosine vs Dot & Domain Mismatch) | [Notes & Demo Code](./day-07-embeddings-similarity-math/) |

## Quickstart

**1. Setup (run once):**
```bash
git clone https://github.com/rajatbuilds07-ai/real-ai-engineer-guidebook.git
cd real-ai-engineer-guidebook
pip install -r requirements.txt
```

**2. Run any episode's demo:**
```bash
# Day 02: Tokens & Context Window
python day-02-tokens-context-raw-output/demo_production_breaks.py

# Day 03: Pydantic Structured Outputs & Retry Loop
python day-03-context-and-structured-outputs/structured_output_demo.py

# Day 04: RAG Chunking (Naive vs Recursive & Parent-Child)
python day-04-rag-chunking/day4_chunking.py

# Day 05: Hybrid Search (BM25 + Vectors + RRF) & Reranking
python day-05-hybrid-search-reranking/hybrid_rerank_demo.py

# Day 06: Layout-Aware PDF Parsing & OCR Fallback
python day-06-layout-aware-pdf-ocr/pdf_parsing_comparison.py

# Day 07: Embeddings (L2 Norm, Cosine vs Dot & Matryoshka Dims)
python day-07-embeddings-similarity-math/embedding_similarity_demo.py
```
