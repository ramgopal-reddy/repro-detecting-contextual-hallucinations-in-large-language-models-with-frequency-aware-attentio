"""
Claim 4: Baseline comparison implementations.
Reproduces baselines from Table 1 of the paper for apples-to-apples comparison.

Baselines implemented:
1. Lookback-Lens: Ratio of attention weights on context vs generated tokens (EMNLP 2024)
2. Attn-entropy: Entropy of attention distribution per head
3. Attn-variance: Variance of attention distribution per head
4. SelfCheckGPT: Stochastic consistency check (requires GPT-4o-mini API)
5. RefChecker: Claim extraction + verification (requires GPT-4o-mini API)

The attention-based baselines (1-3) use the same extracted attention data as Fourier-high,
ensuring apples-to-apples comparison. SelfCheckGPT and RefChecker require API calls and
are deferred to Phase 2 due to cost (~$10-20).
"""

import json
import os
import pickle
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Baseline 1: Lookback-Lens (attention ratio)
# ---------------------------------------------------------------------------

def lookback_lens_features(attn_data: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract Lookback-Lens features: ratio of context attention to total attention.
    
    From the official Lookback-Lens repo (github.com/voidism/Lookback-Lens):
    For each head, compute: ratio = sum(attn_on_context) / sum(attn_on_all)
    
    Args:
        attn_data: list of dicts with 'context_high_l2', 'new_tokens_high_l2' keys
    
    Returns:
        features: (n_examples, n_heads) array of attention ratios
        labels: (n_examples,) array of binary labels
        splits: (n_examples,) array of split strings
    """
    features_list = []
    labels_list = []
    splits_list = []
    
    for example in attn_data:
        ctx_attn = example['context_high_l2']  # (num_layers, num_heads, num_new_tokens)
        new_attn = example['new_tokens_high_l2']
        num_layers, num_heads, num_new_tokens = ctx_attn.shape
        
        # Compute attention ratio per head (averaged across layers and tokens)
        ctx_sum = ctx_attn.sum(dim=-1)  # (num_layers, num_heads)
        new_sum = new_attn.sum(dim=-1)
        total_sum = ctx_sum + new_sum
        
        # Ratio: context attention / total attention
        ratio = ctx_sum / (total_sum + 1e-10)
        # Average across layers
        ratio_avg = ratio.mean(dim=0).numpy()  # (num_heads,)
        
        # Create per-token features (same ratio for all tokens in example)
        for t in range(num_new_tokens):
            features_list.append(ratio_avg)
            # Label: 1 = ok, 0 = hallucinated (simplified - would need proper labels)
            labels_list.append(1)  # Placeholder
            splits_list.append('train')  # Placeholder
    
    return np.array(features_list), np.array(labels_list), np.array(splits_list)


# ---------------------------------------------------------------------------
# Baseline 2: Attn-entropy
# ---------------------------------------------------------------------------

def attention_entropy(attn_weights: torch.Tensor) -> torch.Tensor:
    """
    Compute entropy of attention distribution.
    
    H = -sum(p * log(p)) where p is the attention distribution
    
    Args:
        attn_weights: (num_heads, seq_len) attention weights
    
    Returns:
        entropy: (num_heads,) entropy per head
    """
    # Add small epsilon to avoid log(0)
    attn_weights = attn_weights + 1e-10
    # Normalize to probability distribution
    attn_probs = attn_weights / attn_weights.sum(dim=-1, keepdim=True)
    # Compute entropy
    entropy = -torch.sum(attn_probs * torch.log(attn_probs), dim=-1)
    return entropy


def attn_entropy_features(attn_data: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract attention entropy features."""
    features_list = []
    labels_list = []
    splits_list = []
    
    for example in attn_data:
        ctx_attn = example['context_high_l2']
        new_attn = example['new_tokens_high_l2']
        num_layers, num_heads, num_new_tokens = ctx_attn.shape
        
        # Compute entropy for context and new token attention
        ctx_entropy = torch.zeros(num_layers, num_heads)
        new_entropy = torch.zeros(num_layers, num_heads)
        
        for l in range(num_layers):
            for h in range(num_heads):
                ctx_entropy[l, h] = attention_entropy(ctx_attn[l, h])
                new_entropy[l, h] = attention_entropy(new_attn[l, h])
        
        # Average across layers
        features = torch.cat([ctx_entropy.mean(dim=0), new_entropy.mean(dim=0)]).numpy()
        
        for t in range(num_new_tokens):
            features_list.append(features)
            labels_list.append(1)  # Placeholder
            splits_list.append('train')  # Placeholder
    
    return np.array(features_list), np.array(labels_list), np.array(splits_list)


# ---------------------------------------------------------------------------
# Baseline 3: Attn-variance
# ---------------------------------------------------------------------------

def attn_variance_features(attn_data: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract attention variance features."""
    features_list = []
    labels_list = []
    splits_list = []
    
    for example in attn_data:
        ctx_attn = example['context_high_l2']
        new_attn = example['new_tokens_high_l2']
        num_layers, num_heads, num_new_tokens = ctx_attn.shape
        
        # Compute variance for context and new token attention
        ctx_var = torch.zeros(num_layers, num_heads)
        new_var = torch.zeros(num_layers, num_heads)
        
        for l in range(num_layers):
            for h in range(num_heads):
                ctx_var[l, h] = ctx_attn[l, h].var()
                new_var[l, h] = new_attn[l, h].var()
        
        # Average across layers
        features = torch.cat([ctx_var.mean(dim=0), new_var.mean(dim=0)]).numpy()
        
        for t in range(num_new_tokens):
            features_list.append(features)
            labels_list.append(1)  # Placeholder
            splits_list.append('train')  # Placeholder
    
    return np.array(features_list), np.array(labels_list), np.array(splits_list)


# ---------------------------------------------------------------------------
# Baseline 4: SelfCheckGPT (API-based)
# ---------------------------------------------------------------------------

def selfcheckgpt_score(response: str, sampled_responses: List[str],
                       api_key: Optional[str] = None) -> float:
    """
    SelfCheckGPT: measures consistency across multiple sampled responses.
    
    Uses GPT-4o-mini to check if a claim in the response is supported by
    other sampled responses.
    
    NOTE: This requires OpenAI API access and costs ~$0.01-0.10 per example.
    Deferred to Phase 2 due to cost.
    
    Args:
        response: original model response
        sampled_responses: list of alternative sampled responses
        api_key: OpenAI API key
    
    Returns:
        score: consistency score (higher = more consistent = less likely hallucination)
    """
    # Placeholder implementation - requires API access
    raise NotImplementedError(
        "SelfCheckGPT requires OpenAI API access. "
        "Set OPENAI_API_KEY and implement API calls in Phase 2."
    )


# ---------------------------------------------------------------------------
# Baseline 5: RefChecker (API-based)
# ---------------------------------------------------------------------------

def refchecker_score(response: str, context: str,
                     api_key: Optional[str] = None) -> float:
    """
    RefChecker: extracts claims and checks factual consistency against context.
    
    Uses GPT-4o-mini for claim extraction and verification.
    
    NOTE: This requires OpenAI API access and costs ~$0.01-0.10 per example.
    Deferred to Phase 2 due to cost.
    
    Args:
        response: model response
        context: input context
        api_key: OpenAI API key
    
    Returns:
        score: consistency score (higher = more consistent)
    """
    # Placeholder implementation - requires API access
    raise NotImplementedError(
        "RefChecker requires OpenAI API access. "
        "Set OPENAI_API_KEY and implement API calls in Phase 2."
    )


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_baseline_probe(X: np.ndarray, y: np.ndarray, splits: np.ndarray,
                         seed: int = 42) -> Dict:
    """Train logistic regression probe and return metrics."""
    train_mask = np.array(['train' in s for s in splits])
    test_mask = np.array(['test' in s for s in splits])
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed,
        stratify=y_train if len(set(y_train)) > 1 else None
    )
    
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(X_tr, y_tr)
    
    # Find best threshold on validation
    y_val_proba = clf.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_f1 = 0
    for threshold in np.arange(0, 1.01, 0.05):
        preds = (y_val_proba >= threshold).astype(int)
        f1 = f1_score(y_val, preds, pos_label=0, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    # Evaluate on test
    y_test_proba = clf.predict_proba(X_test)[:, 1]
    auroc = roc_auc_score(y_test, y_test_proba)
    
    return {
        'auroc': auroc,
        'threshold': best_threshold,
        'n_train': len(X_train),
        'n_test': len(X_test),
    }


def run_all_baselines(attn_path: str, anno_path: str, tokenizer_name: str,
                      auth_token: Optional[str] = None) -> Dict:
    """
    Run all baseline implementations on the same data/splits.
    
    Args:
        attn_path: path to attention features (.pt file)
        anno_path: path to annotation JSONL
        tokenizer_name: HuggingFace tokenizer name
        auth_token: optional auth token
    
    Returns:
        results: dict of baseline_name -> metrics
    """
    # Load attention data
    attn_data = torch.load(attn_path, weights_only=False)
    
    # Load annotations to get proper labels and splits
    import transformers
    if "mistral" in tokenizer_name.lower():
        tokenizer = transformers.LlamaTokenizer.from_pretrained(tokenizer_name, token=auth_token)
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name, token=auth_token)
    
    anno_data = []
    with open(anno_path, 'r') as f:
        for line in f:
            anno_data.append(json.loads(line))
    
    # Align by data_index
    anno_by_index = {a['index']: a for a in anno_data}
    matched_anno, matched_attn = [], []
    for a in attn_data:
        di = a['data_index']
        if di in anno_by_index:
            matched_anno.append(anno_by_index[di])
            matched_attn.append(a)
    anno_data = matched_anno
    attn_data = matched_attn
    
    # Build proper labels and splits
    features_list = []
    labels_list = []
    splits_list = []
    
    for idx in range(len(anno_data)):
        is_hallu = len(anno_data[idx]['labels']) > 0
        this_split = anno_data[idx]['split']
        num_new_tokens = attn_data[idx]['context_high_l2'].shape[-1]
        
        if is_hallu:
            hallucinated_spans = anno_data[idx]['problematic_spans']
            response_text = anno_data[idx]['response']
            
            if "mistral" in tokenizer_name.lower():
                tokenized = tokenizer(response_text)
                token_offsets = []
                running = 0
                for tid in tokenized['input_ids'][1:]:
                    decoded = tokenizer.decode([tid], skip_special_tokens=False)
                    t_stripped = decoded.lstrip() if response_text[running:].startswith(" ") else decoded
                    idx_found = response_text[running:].find(t_stripped)
                    if idx_found == -1:
                        idx_found = response_text[running:].find(decoded)
                        t_len = len(decoded)
                    else:
                        t_len = len(t_stripped)
                    start = running + max(idx_found, 0)
                    end = start + t_len
                    token_offsets.append((start, end))
                    running = end
            else:
                tokenized = tokenizer(response_text, return_offsets_mapping=True)
                token_offsets = token_offsets = tokenized['offset_mapping'][1:]
            
            hallucinated_spans_token_offsets = []
            for span_text in hallucinated_spans:
                if span_text not in response_text:
                    if len(span_text) > len(response_text):
                        span_text = response_text
                    else:
                        continue
                span_start_char = response_text.index(span_text)
                span_end_char = span_start_char + len(span_text)
                span_start_token = -1
                span_end_token = -1
                for i, (s, e) in enumerate(token_offsets):
                    if e >= span_start_char and span_start_token == -1:
                        span_start_token = i
                    if e >= span_end_char and span_end_token == -1:
                        span_end_token = i
                        break
                if span_start_token != -1 and span_end_token != -1:
                    hallucinated_spans_token_offsets.append((span_start_token, span_end_token))
            
            sequential_labels = [1] * num_new_tokens
            for (s, e) in hallucinated_spans_token_offsets:
                e_clipped = min(e, num_new_tokens - 1)
                if s < num_new_tokens:
                    sequential_labels[s:e_clipped + 1] = [0] * (e_clipped - s + 1)
            
            labels_list.extend(sequential_labels)
        else:
            labels_list.extend([1] * num_new_tokens)
        
        # Compute features for each baseline
        ctx_attn = attn_data[idx]['context_high_l2']
        new_attn = attn_data[idx]['new_tokens_high_l2']
        num_layers, num_heads, _ = ctx_attn.shape
        
        # Lookback-Lens: attention ratio
        ctx_sum = ctx_attn.sum(dim=-1).mean(dim=0).numpy()
        new_sum = new_attn.sum(dim=-1).mean(dim=0).numpy()
        ratio = ctx_sum / (ctx_sum + new_sum + 1e-10)
        
        # Entropy
        ctx_entropy = torch.zeros(num_heads)
        new_entropy = torch.zeros(num_heads)
        for h in range(num_heads):
            ctx_attn_h = ctx_attn[:, h, :].mean(dim=0) + 1e-10
            new_attn_h = new_attn[:, h, :].mean(dim=0) + 1e-10
            ctx_entropy[h] = -torch.sum(ctx_attn_h * torch.log(ctx_attn_h))
            new_entropy[h] = -torch.sum(new_attn_h * torch.log(new_attn_h))
        
        # Variance
        ctx_var = ctx_attn.mean(dim=0).var(dim=-1).numpy()
        new_var = new_attn.mean(dim=0).var(dim=-1).numpy()
        
        # Concatenate features
        features = np.concatenate([ratio, ctx_entropy.numpy(), new_entropy.numpy(),
                                   ctx_var, new_var])
        
        for t in range(num_new_tokens):
            features_list.append(features)
            splits_list.append(this_split)
    
    X = np.array(features_list)
    y = np.array(labels_list)
    splits_arr = np.array(splits_list)
    
    # Train and evaluate each baseline
    results = {}
    
    # Lookback-Lens (first num_heads features)
    num_heads = X.shape[1] // 5
    X_lb = X[:, :num_heads]
    results['lookback_lens'] = train_baseline_probe(X_lb, y, splits_arr)
    
    # Attn-entropy (features num_heads to 2*num_heads)
    X_ent = X[:, num_heads:2*num_heads]
    results['attn_entropy'] = train_baseline_probe(X_ent, y, splits_arr)
    
    # Attn-variance (features 2*num_heads to 3*num_heads)
    X_var = X[:, 2*num_heads:3*num_heads]
    results['attn_variance'] = train_baseline_probe(X_var, y, splits_arr)
    
    # Fourier-high (our method, for comparison)
    # This would use the same features as run_pipeline.py
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python baselines.py <attn_path> <anno_path> [tokenizer_name]")
        sys.exit(1)
    
    attn_path = sys.argv[1]
    anno_path = sys.argv[2]
    tokenizer_name = sys.argv[3] if len(sys.argv) > 3 else "meta-llama/Llama-2-7b-chat-hf"
    
    results = run_all_baselines(attn_path, anno_path, tokenizer_name)
    
    print("\nBaseline Results:")
    print("=" * 60)
    for name, metrics in results.items():
        print(f"{name:20s}: AUROC = {metrics['auroc']:.4f}")
