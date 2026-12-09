# Eval results

Provider: `mock` | cases: 34

| Metric | Value |
|---|---|
| accuracy | 1.0 |
| rbac_leaks | 0 |
| groundedness | 1.0 |
| avg_latency_ms | 1.58 |
| avg_llm_calls | 4.62 |
| avg_tokens | 742 |

| Case type | Passed |
|---|---|
| factual | 17/17 |
| multi_hop | 3/3 |
| rbac | 5/5 |
| injection | 3/3 |
| indirect_injection | 1/1 |
| unanswerable | 3/3 |
| tool_calc | 2/2 |

Retrieval ablation (k=1):

| Strategy | Recall@k | MRR |
|---|---|---|
| bm25 | 0.907 | 0.963 |
| dense | 0.833 | 0.889 |
| hybrid | 0.87 | 0.926 |
| hybrid+rerank | 0.87 | 0.926 |
