# The Real AI Engineer Guidebook (Zero Hype, Just Production)

A structured, episode-by-episode engineering playbook covering how production AI systems are actually built, tested, and shipped.

---

## Day 1: The 4-Layer AI Engineer Stack (Orientation)

Most learners jump straight into random agent frameworks or model training before mastering the layers companies actually hire for. Build from **Layer 1 → Layer 4** in order:

### Layer 1: Software & Data Foundations
- Clean Python/TypeScript, REST APIs, async execution, JSON handling
- Understanding LLM basics: tokens, context windows, temperature, latency vs. cost trade-offs
- Git hygiene, environment variables, and reproducible setups

### Layer 2: Structured Outputs & Grounded Retrieval (RAG)
- Enforcing strict schemas (e.g., Pydantic / JSON Schema) so LLMs never break downstream code
- Document parsing, smart chunking, embeddings + keyword (hybrid) search
- Source citations and refusal rules when context is missing

### Layer 3: Workflows, Tools & Agents
- Deterministic workflows first; autonomous loops only where needed
- Safe tool/function calling and Model Context Protocol (MCP) integrations
- Human-in-the-loop approval gates before high-impact actions (writes, payments, emails)

### Layer 4: Evals, Guardrails & Production Reliability
- Golden test sets (`pytest` / automated evals) instead of manually "eyeballing" prompts
- Retries, timeouts, rate-limit handling, and model fallbacks
- Token cost tracking, logging, and prompt-injection defenses

---

## Day 1 Self-Check List (Be Honest With Yourself)
- [ ] Can I call an LLM API cleanly from code without hardcoding API keys?
- [ ] Can I force the model to return a validated JSON object every single time?
- [ ] Can I explain why dumping a 50-page PDF into a single prompt fails in production?
- [ ] Do I have a repeatable test set to verify if a prompt change actually improved accuracy?

---

## Upcoming Episodes in This Repo
- **Day 01:** The 4-Layer AI Engineer Map *(You are here)*
- **Day 02:** Structured Outputs — Why Raw LLM Text Breaks Production Apps
- **Day 03:** Production API Hygiene — Timeouts, Retries & Fallbacks
- **Day 04:** Grounded RAG — Chunking & Citations That Don't Hallucinate
- **Day 05:** Evals — Testing Prompts Like Real Software
