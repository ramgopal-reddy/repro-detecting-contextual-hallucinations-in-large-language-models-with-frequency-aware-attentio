# Claim 4: Baseline Comparison


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_b775d4d9cdb1", "created_at": "2026-07-19T16:09:24+00:00", "title": "Status: Partially Implemented"}
-->
## Status: Partially Implemented

**Implemented baselines:**
1. **Lookback-Lens:** Attention ratio (context vs generated) - reimplemented
2. **Attn-entropy:** Entropy of attention distribution per head
3. **Attn-variance:** Variance of attention distribution per head

**Deferred baselines (require API calls):**
4. **SelfCheckGPT:** Stochastic consistency check (requires GPT-4o-mini, ~0-20)
5. **RefChecker:** Claim extraction + verification (requires GPT-4o-mini, ~0-20)

**Paper's reported gaps:**
- Fourier-high vs Lookback-Lens: 2.4% AUROC gap
- Fourier-high vs SelfCheckGPT/RefChecker: 5-15% gap

**Implementation:** `baselines.py`
