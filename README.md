# The Real AI Engineer Guidebook (Zero Hype, Just Production)

A structured, episode-by-episode engineering playbook covering how production AI systems are actually built, tested, and shipped.

## Episode Index

| Day | Topic | Notes & Code |
| :--- | :--- | :--- |
| **Day 01** | The 4-Layer AI Engineer Stack (Orientation) | [View Notes](./day-01-roadmap/) |
| **Day 02** | Why Raw LLM Output Breaks in Production (Tokens, Context & Raw Text) | [Notes & Demo Code](./day-02-tokens-context-raw-output/) |
| **Day 03** | Controlling Context & Enforcing Structured Outputs (Pydantic & Retry Loops) | [Notes & Demo Code](./day-03-context-and-structured-outputs/) |
| **Day 04** | Production RAG: Why Naive Chunking Breaks Retrieval (Recursive & Parent-Child) | [Notes & Demo Code](./day-04-rag-chunking/) |

## Quickstart

```bash
git clone [https://github.com/rajatbuilds07-ai/real-ai-engineer-guidebook.git](https://github.com/rajatbuilds07-ai/real-ai-engineer-guidebook.git)
cd real-ai-engineer-guidebook
pip install -r requirements.txt

# Day 02 demo
python day-02-tokens-context-raw-output/demo_production_breaks.py

# Day 03 demo
python day-03-context-and-structured-outputs/structured_output_demo.py

# Day 04 demo
python day-04-rag-chunking/day4_chunking.py
