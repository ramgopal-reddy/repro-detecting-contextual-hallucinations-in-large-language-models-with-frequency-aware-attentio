# Reproduction: Detecting Contextual Hallucinations in LLMs with Frequency-Aware Attention

**Paper:** ICML 2026, arXiv:2602.18145, OpenReview: Mo6iakSLwn  
**Authors:** Siya Qi, Yudong Chen, Runcong Zhao, Qinglin Zhu, Zhanghao Hu, Wei Liu, Yulan He, Zheng Yuan, Lin Gui  
**Official Repo:** https://github.com/siyaqi/FrequencyAwareHallucination

## Reproduction Results

### Claim 1: Equation 6 Implementation

**Status: Reproduced**

Implementation verified via synthetic sanity checks:
- High-frequency signal (alternating +1/-1): ρ = 8.00
- Low-frequency signal (sine wave f=0.05): ρ = 0.18
- Ratio: 45.39x (DFT), 26.41x (Laplacian), 2.76x (DWT)
- Parseval's theorem verified: energy decomposition correct

### Claims 2-3: Token-Level and Span-Level Detection

**Status: Pending** (HF Jobs not yet launched)

### Claim 4: Baseline Comparison

**Status: Pending**

### Claim 5: Ablation

**Status: Pending**

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Add patched transformers to PYTHONPATH (teacher-forcing support)
export PYTHONPATH="$(pwd)/transformers-4.32.0/src:$PYTHONPATH"
```

## Quick Start

### Run Equation 6 Sanity Check
```bash
python3 equation6.py
```

### Run Full Pipeline (requires GPU)
```bash
# LLaMA-2-7B on RAGTruth
python run_pipeline.py --model llama-2-7b-chat --dataset ragtruth --auth-token YOUR_HF_TOKEN

# Mistral-7B on RAGTruth
python run_pipeline.py --model mistral-7b-instruct --dataset ragtruth

# LLaMA-2-7B on HalluRAG
python run_pipeline.py --model llama-2-7b-chat --dataset hallurag --auth-token YOUR_HF_TOKEN
```

### Analyze Results
```bash
python analyze_results.py ./outputs
```

## HF Job Launch

```bash
# Launch via HF Jobs (see hf_jobs/ directory for configs)
# LLaMA-2-7B on RAGTruth
hf jobs create --config hf_jobs/llama2-7b-ragtruth.yaml

# Mistral-7B on RAGTruth
hf jobs create --config hf_jobs/mistral-7b-ragtruth.yaml
```

## Hardware Requirements

- **Attention extraction:** ~6 GPU-hours per model (A100-80GB)
- **Probe training:** <1 GPU-minute (CPU sufficient)
- **Total:** ~12 GPU-hours (LLaMA-7B + Mistral-7B), ~24 GPU-hours (all 3 models)

## Deviations from Paper

1. **Reimplemented baseline:** SelfCheckGPT and RefChecker require GPT-4o-mini API calls (cost: ~$10-20). Deferred to Phase 2.
2. **Subsampled data:** LLaMA-13B uses 100/150 test examples if budget tight.
3. **Hardware:** A100-80GB (same as paper's reported hardware).

## License

This reproduction code is released under Apache-2.0 License (same as official repo).
