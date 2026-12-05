<!-- AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent. -->
<!-- Link: https://www.kaggle.com/code/dhruvtibarewal/name-that-llm-fully-reproducible; author: Dhruv Tibarewal-->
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

## "Name That LLM — Fully Reproducible Two-Stage Ensemble" (public LB 0.651; read Dec 5)

By Dhruv Tibarewal: https://www.kaggle.com/code/dhruvtibarewal/name-that-llm-fully-reproducible
(local copy: `../name-that-llm examples/name-that-llm-fully-reproducible.ipynb`). The notebook credits
Nishant Dahal, Nuri Dudak, prvsiyan, Kirill Tymchyshyn and Joseph Adamski for the ideas it builds on. Inference only: every member is trained elsewhere and
loaded from public datasets; about 7 h on 2×T4, offline.

**Members** (their 5-fold out-of-fold BA, prompt-grouped `GroupKFold`):

| Member | Training data | OOF BA |
|---|---|---|
| Qwen3-14B-Base, LoRA r16, first 27 layers | 120k pool → official train | 0.634 |
| Qwen2.5-14B / Qwen3-8B / Llama-3.1-8B, same recipe; a second Qwen3-14B | 84–120k pool → official | 0.597–0.615 |
| DeBERTa-v3-large, full fine-tune | 61k pool → official | 0.546 |
| 4-view n-gram SVM | official + 120k pool | 0.47 |

- **LoRA recipe:** truncated decoder; mean-pooled hidden states from 8 depths, one LayerNorm each; a plain
  head plus a "prompt-centred" head trained on same-prompt triples. **Two stages:** 2 epochs on the pool,
  then 2 epochs on the 2,699 official rows. Five fold adapters plus a full-data adapter, averaged.
  About 10 A100-hours for the 14B stage 1 alone.
- **Pool (`nlm_pool_v5`, 119,899 passages):** a public 122k clean pool plus their own generations, minus any
  train text, minus passages with a punctuation mark their model never uses in train, minus passages with
  content TF-IDF cosine ≥ 0.3 to any train passage.
- **Combination:** recover test prompts by capped topic clustering (≤ 18 per cluster); centred heads on
  recovered clusters; a shared-prompt Gaussian model (*author mean + prompt effect + noise*); 15% of a
  public frozen-feature stack; 10% of an "ATLAS" likelihood score, only where the top-2 margin < 0.3;
  then Sinkhorn balancing, typography guards and one-model-per-prompt assignment in near-complete clusters.

**Where the score comes from** (their own leaderboard log):

| Change | Public LB |
|---|---|
| Two-stage LoRAs on a 38k pool + n-gram SVM | 0.592 |
| + shared-prompt Gaussian, guards, group assignment, public checkpoints | 0.600 |
| + 10% ATLAS | 0.605 |
| + Llama-3.1-8B, complementary stack | 0.611 |
| + another team's two-stage checkpoints | 0.619 |
| + own members retrained on the 120k pool, 2 stage-1 epochs | **0.651** |

- **Data volume dominates:** on a 38k pool four different backbones all ended near 0.57; on 120k the 14B
  reached 0.634. Two stage-1 epochs beat one by +1.1 points; three were worse. "Everything else we tried
  was worth ±0.3 or less."
- **Did not help:** ModernBERT-large (+0.6 OOF but −0.6 LB), family-expert heads, OLMo-2-13B, seed
  averaging, dropping any pool source, re-tuning the ATLAS weight, 3 stage-1 epochs.
- **Balancing:** worth about +1 LB point although neutral in CV, because the hidden test's class mix is
  uneven and balanced accuracy rewards recall on rare models.
- **The hidden test is mostly singletons** (few complete prompt groups): group tricks only apply where the
  test itself shows a cluster, so validate per passage.
- **Noise:** identical notebooks scored 0.600 and 0.605 on reruns; single-fold numbers swing by ±2 points.

**Comparison with our results (for the paper):**

| | Theirs | Ours |
|---|---|---|
| 4-view n-gram SVM + external data | 0.47 (120k pool) | 0.443 ± 0.014 CV, 0.461 holdout (37k pool) |
| Gain from external data | 38k → 120k pool: 0.57 → 0.634 (14B LoRA) | 0.379 → 0.443 (+0.064 CV), 0.385 → 0.461 holdout |
| DeBERTa-v3 + external data | large, two-stage, 61k: 0.546 | small, one mixed stage, 37k: 0.337 ± 0.021 |
| Best result | 0.651 public LB (7-model ensemble) | 0.443 CV / 0.461 holdout (single n-gram model) |

- **Our n-gram pipeline matches theirs:** 0.443 vs 0.47 with about a third of their external data. The
  gap to 0.65 comes from multi-billion-parameter LoRA models, a 3× larger pool and many A100-hours, not
  from anything missing in our n-gram setup.
- **Independent agreement on the main finding:** external data is the largest single gain for both teams.
- **Our DeBERTa gap has a known cause:** in our single mixed stage the n-gram class weights gave each
  official row a loss weight of about 11 and each external row about 0.5, so the pool barely shaped the model. Their two-stage schedule avoids this (see the list below).
- **Optimizations from this notebook that could close our DeBERTa gap (not run; future work):**
  1. **Two-stage training:** fine-tune on the external pool first, then on the official rows at a lower
     learning rate, instead of one mixed stage with class weights. Fixes the weighting problem above.
  2. **A larger model:** DeBERTa-v3-large (~435M parameters) instead of small (~140M); about 3–4× slower.
  3. **More external data:** their 61–120k-passage pools vs our 37k; their own log shows pool size is the
     biggest lever (0.57 → 0.634).
  4. **Longer training:** 2 epochs on the pool + 2–3 on official data; our loss was still falling after 3.
  5. **Longer inputs:** more than our 256 tokens, so the longest passages are not cut off.
  6. **Fold averaging:** average the 5 fold models plus a full-data model at test time.
- **Both teams see sibling models as the hard part:** GLM-5.3 vs GLM-5.3-flash and the Gemini flash
  models stay confused even at 0.63+.
- **Comparability caveats:** their numbers are public-LB or OOF over all 150 prompts (no separate
  holdout); ours are 5-fold CV on 120 prompts plus one 30-prompt holdout. Their pool filter is against all
  train passages, ours against each validation fold. Treat the comparison as approximate (LB noise ~±0.5
  points, fold noise ±2).
- **Possible paper sentence:** "A public 0.651 leaderboard ensemble reports 0.47 for the same four-view
  n-gram model with 3× more external data; our 0.443 is consistent with it, and the remaining gap requires
  LoRA-tuned 8–14B decoders that exceed our compute budget."

## Common themes behind the high scores

1. External data, two-stage training (external → official).
2. Large decoders adapted with LoRA, truncated, multi-depth pooled.
3. Diverse members (n-grams, encoders, decoders of different families), fold ensembles.
4. Soft use of topic structure (centering, Gaussian prompt model), not hard assignment.
5. Log-space blending with coarse OOF-chosen weights.
6. Partial class balancing.
7. Engineering for 2×T4 / 9 h / offline: quantization, staging to local disk, time budgets, fail-closed.

## What we adopted (status Dec 5)

- Four-view TF-IDF + style features (done: `configs/experiments/four_view*.yaml`).
- External data in the training folds only, with a per-fold topic filter (done: `src/external.py`; +0.064 CV).
- DeBERTa-v3-small on the same `configs/splits.csv` (done: 0.337 with external data). The notebook's
  DeBERTa optimizations (two-stage training, v3-large, a bigger pool) are listed above as future work.
- Log-space blending with nested weights (done: `src/run_blend.py`; a tie with the n-gram model).
- Partial balancing (`src/blend.py: balance`): available, not used in reported results.
- Not adopted (compute or time): LoRA-tuned decoders, test-prompt clustering and assignment, ATLAS.
- Public LB noise: ~±0.012 at BA ≈ 0.63 on ~1,600 public rows. Treat differences under ~0.02 as ties unless CV agrees.
