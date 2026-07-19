# Claims 2-3: Token and Span Level Detection


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_d75664afef13", "created_at": "2026-07-19T16:08:55+00:00", "title": "Status: Pending (HF Jobs not yet launched)"}
-->
## Status: Pending (HF Jobs not yet launched)

**Scope:** 3 models × 2 datasets (RAGTruth, HalluRAG)
- LLaMA-2-7B-chat (gated, requires HF token)
- LLaMA-2-13B-chat (gated, requires HF token)
- Mistral-7B-Instruct-v0.1 (public)

**Tolerance:** ±0.03 AUROC = reproduced, ±0.06 = partial

**Seeds:** 3 seeds (42, 123, 456) per model/dataset

**Pipeline:** `run_pipeline.py` with HF Job configs in `hf_jobs/`
