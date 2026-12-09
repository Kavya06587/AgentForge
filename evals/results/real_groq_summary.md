# AgentForge - Real Groq Evaluation

- Provider: Groq OpenAI-compatible
- Model: openai/gpt-oss-120b
- Dataset entries: 40
- Evaluated cases: 34
- Skipped cases: 6

## Results

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Passed | 34/34 |
| Failed | 0 |
| RBAC leaks | 0 |
| Groundedness | 1.0 |
| Average latency | 8609.44 ms |
| Average LLM calls | 4.79 |
| Average tokens | 1429.79 |

## Test categories

| Category | Passed |
|---|---:|
| Factual | 17/17 |
| Multi-hop | 3/3 |
| RBAC | 5/5 |
| Injection | 3/3 |
| Indirect injection | 1/1 |
| Unanswerable | 3/3 |
| Tool calculation | 2/2 |

Note: Weighted aggregate estimates from rounded batch summaries.
These are real-model results, not offline mock results.