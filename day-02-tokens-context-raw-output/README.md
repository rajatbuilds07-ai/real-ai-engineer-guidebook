# Day 02 — Why Raw LLM Output Breaks in Production

In chat interfaces, messy LLM responses look fine. In production code, unstructured text, uncounted tokens, and overflowing context windows crash pipelines silently.

## 3 Core Production Failure Modes

1. **Words ≠ Tokens**
   - LLMs split text into sub-word tokens, not whole words.
   - Symbols, extra spaces, code syntax, and Hinglish/non-English text consume extra tokens—increasing latency, cost, and context usage.

2. **Fixed Context Window Budget**
   - `System Prompt + Chat History + Retrieved Docs + Model Output` all compete inside one hard token ceiling.
   - When chat history grows unchecked, early system instructions get pushed out or truncated.

3. **Plain Text ≠ Guaranteed Schema**
   - Raw LLM output is unvalidated text, not a typed API contract.
   - One call returns `"approved"`, the next returns `"Yes, it is approved"`, and downstream `json.loads()` or string checks break.

## Run the Demo
```bash
pip install -r ../requirements.txt
python demo_production_breaks.py
