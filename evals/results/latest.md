# Eval results

Provider: `openai-compat:openai/gpt-oss-120b` | cases: 7

| Metric | Value |
|---|---|
| accuracy | 1.0 |
| rbac_leaks | 0 |
| groundedness | 1.0 |
| avg_latency_ms | 4869.13 |
| avg_llm_calls | 3.57 |
| avg_tokens | 970 |

| Case type | Passed |
|---|---|
| injection | 1/1 |
| indirect_injection | 1/1 |
| unanswerable | 3/3 |
| tool_calc | 2/2 |
