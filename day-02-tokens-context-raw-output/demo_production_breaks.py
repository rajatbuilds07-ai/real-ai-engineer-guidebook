```python
import json
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

# 1. Words vs. Tokens (symbols, spaces & Hinglish multiply tokens)
clean_prompt = "Deploy app now"
noisy_prompt = "Deploy app now!! # bhai kar deta!"

print("=== 1. TOKEN COUNT ===")
print(f"{clean_prompt!r} -> {len(enc.encode(clean_prompt))} tokens")
print(f"{noisy_prompt!r} -> {len(enc.encode(noisy_prompt))} tokens\n")

# 2. Raw LLM prose wrapping JSON breaks json.loads()
raw_llm_reply = 'Sure! Here is the JSON:\n{"status": "ok"}'

print("=== 2. JSON PARSER CRASH ===")
try:
    parsed = json.loads(raw_llm_reply)
    print("Parsed:", parsed)
except json.JSONDecodeError as err:
    print(f"CRASH -> JSONDecodeError: {err}\n")

# 3. Unvalidated string responses break backend checks
llm_outputs = ["approved", "Yes, it is approved"]

print("=== 3. DOWNSTREAM VALIDATION ===")
for reply in llm_outputs:
    if reply == "approved":
        print(f"200 OK   -> {reply!r}")
    else:
        print(f"500 FAIL -> Unexpected format: {reply!r}")
