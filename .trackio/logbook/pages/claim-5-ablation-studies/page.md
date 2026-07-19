# Claim 5: Ablation Studies


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_e728c7d5831a", "created_at": "2026-07-19T16:09:45+00:00", "title": "Status: Implemented (pending execution)"}
-->
## Status: Implemented (pending execution)

**Ablation 1: High/Low/Full Spectrum (Figure 4)**
- High-pass: |freq| >= 0.45 (top 10% of spectrum)
- Low-pass: |freq| < 0.05 (bottom 10% of spectrum)
- Full-spectrum: all frequencies retained
- Expected: High-pass >> Low-pass ≈ Full-spectrum

**Ablation 2: Top-K Head Pruning (Table 3)**
- Rank heads by |classifier coefficient|
- Evaluate AUROC for K ∈ {10, 50, 100, all}
- Paper's claim: Top-100 heads recover >95% of full AUROC

**Implementation:** `run_pipeline.py` (built-in ablation functions)
