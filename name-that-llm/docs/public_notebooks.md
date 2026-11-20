# Notes on public Kaggle notebooks

Ideas only. Per our proposal, we read public work for high-level ideas and
never copy code. Any idea we adopt goes in `docs/citations.md` and the paper.

## Five approaches (Joyce's survey)

| Notebook | Model | Key idea | Caveat noted |
|---|---|---|---|
| TF-IDF Baseline V2 (cosheimil) | LinearSVC, balanced weights | Word 1–2 + char 3–5 TF-IDF, capped at 25k/35k features | Row-split CV; TF-IDF fit before splitting |
| LR with style features (forum 751802) | Separate LR per view, geometric-mean blend | ~60 style features (curly apostrophes, em-dashes) | Cluster assignment lowered public LB |
| Style-aware char n-grams (yangkuangou, CV 0.384) | One LinearSVC on 4 weighted views | Word-shape and function-word views reduce topic | — |
| Enhanced classical pipeline (ghaithmechi) | SVC/LR → XGBoost/LightGBM/CatBoost stack | Stacking first-stage scores | First stage saw labels of inner folds (leaky stacking) |
| LoRA × adaptive centering (lucasboesen) | Ensemble incl. LoRA on Qwen3-8B | Frozen-LLM features, topic-cluster centering, external passages | Large compute |

## Two-stage LoRA part two / "complement" notebook (public LB 0.620 → 0.636)

- **Biggest lever was data**: ~76–84k public competitor-generated passages; four backbones stalled at 0.569 on a 35k pool, same Qwen3-14B reached 0.611 on the larger pool.
- Pool filters: 30–300 words, no markdown, deduplicated, drop punctuation never seen in host data, drop a Fable source written with a system prompt, **drop pool passages with TF-IDF cosine ≥ 0.3 to any train passage** (keeps grouped CV honest).
- Members: 4-view SVC (0.473 alone with pool), Qwen3-14B LoRA (0.611), Qwen2.5-14B LoRA (0.569), DeBERTa-v3-large full fine-tune (0.546). Blend + Sinkhorn: CV 0.642, LB 0.620.
- LoRA details: truncated trunk (first 27/40 layers), mean-pooled hidden states at 8 depths, LayerNorm per depth, linear head; adapter merged before inference.
- Centred twin: cluster test passages by topic, subtract cluster mean from features, score with a separately trained centred head (weight 0.1).
- Final blend: geometric (log-prob) with round weights chosen on OOF; then full Sinkhorn to equal class totals.
- Did **not** help: bigger models, seed averaging, family-specific gates, hard one-per-model assignment, stacker instead of fixed weights.
- Bug worth remembering: Kaggle's Qwen3 tokenizer appended a different end token than training, silently changing 14% of predictions.

## 0.679 "native ensemble" and "Multi-backbone expert ensemble" (Atlas V9 lineage)

- Same lineage and shared code as above, scaled up: Qwen3-8B/14B, Qwen2.5-14B, Llama-3.1-8B LoRAs; Qwen3-Embedding-8B with an instruction prompt; a ~27B Qwen expert quantized to 3–4 bits; ModernBERT/DeBERTa/ELECTRA encoders.
- 5 fold-specific adapters per backbone, averaged.
- Topic grouping via embedding similarity; centred heads and a Gaussian "class mean + prompt effect + noise" model.
- **Partial balancing**: alpha 0.25 per fold (0.679) or Sinkhorn strength 0.30 (Atlas), not full Sinkhorn.
- External data: the 27B expert trained on ~120k external rows + official data.

## Common themes behind the high scores

1. External data, two-stage training (external → official).
2. Large decoders adapted with LoRA, truncated, multi-depth pooled.
3. Diverse members (n-grams, encoders, decoders of different families), fold ensembles.
4. Soft use of topic structure (centering, Gaussian prompt model), not hard assignment.
5. Log-space blending with coarse OOF-chosen weights.
6. Partial class balancing.
7. Engineering for 2×T4 / 9 h / offline: quantization, staging to local disk, time budgets, fail-closed.

## What applies to us now (official data only)

- Four-view TF-IDF + style features (done: `configs/experiments/four_view*.yaml`).
- Log-space blending and partial balancing (`src/blend.py`).
- Later: DeBERTa-v3 on the same `configs/splits.csv`; frozen multi-depth features from a small open decoder; topic-centred features.
- Public LB noise: ~±0.012 at BA ≈ 0.63 on ~1,600 public rows. Treat differences under ~0.02 as ties unless CV agrees.
