# Resume & Interview Guide

## Resume bullets (edit numbers after YOU run evals with a real LLM)
**AgentForge — Secure Agentic RAG Platform** | Python, FastAPI, LLM agents, MCP, RAG, Docker, GitHub Actions
- Built an agentic RAG system with a self-correcting graph (route → decompose → retrieve → grade → rewrite → generate → verify), answering multi-hop questions with verified citations and abstaining when evidence is insufficient.
- Implemented hybrid retrieval (from-scratch BM25 + dense embeddings fused via Reciprocal Rank Fusion + reranking) and measured it against BM25/dense baselines with an ablation harness (`recall@k`, MRR).
- Designed role-based access control enforced **pre-retrieval**, plus prompt-injection (direct and indirect/poisoned-document) defences and PII redaction; achieved **0 cross-role leaks** across an adversarial eval suite.
- Created a 40-case evaluation framework wired into CI that blocks merges on RBAC leakage or accuracy regression; added per-request tracing (latency, tokens, LLM calls).
- Exposed the system via FastAPI, CLI, Streamlit and an **MCP server**; provider-agnostic across OpenAI-compatible APIs, Ollama and Claude.

## 60-second pitch
"I wanted to go beyond a RAG demo and build what breaks in production: access control, hallucination, prompt injection, and regressions. The agent is an explicit state graph, retrieval is hybrid with RBAC applied before scoring, every answer is verified against its sources or the system abstains, and a CI eval suite fails the build if anything leaks."

## Questions you should be ready for
1. **Why filter by role before retrieval, not after?** Post-filtering leaks via reranker/LLM/logs and shrinks top-k; pre-filtering removes the data from the whole pipeline.
2. **Why RRF?** Score scales of BM25 and cosine differ; rank-based fusion needs no calibration.
3. **How do you detect hallucination?** A verification step checks each claim against retrieved context; ungrounded → abstain. Limitation: the judge can be wrong — discuss LLM-as-judge calibration.
4. **What is indirect prompt injection and how do you handle it?** Instructions hidden in retrieved documents; chunks matching injection patterns are dropped, and the system prompt tells the model to treat context as data. Limitation: regex is not enough alone — discuss classifiers/LLM-based detection.
5. **What would you change at 10M documents?** Vector DB (pgvector/Qdrant) with ANN, metadata filtering for RBAC, async ingestion, caching, a cross-encoder reranker on top-50 only.
6. **How do you know a change is an improvement?** The eval suite + ablation table, gated in CI.
7. **Known weaknesses (say them first!):** small synthetic corpus; heuristic reranker; regex-based injection filter; in-memory index; mock-LLM metrics.

## Make it *yours* (do at least two before applying)
- Replace the sample docs with a real domain (your college handbook, a public API's docs, legal/medical open data) and rebuild the eval set.
- Run the ablation with `sentence-transformers` and a real LLM; paste the real table in the README.
- Deploy publicly (Render / Fly.io / HF Spaces) and add the live link + a 60-second demo GIF.
- Write a short blog post: "What broke when I tried to make RAG safe".
