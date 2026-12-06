# Citations: ideas adopted from others

Add a row whenever we use an idea from a public notebook, paper or forum post.
Ideas only; we do not copy code (see proposal, "Code Resources").

| Idea | Where we use it | Source |
|---|---|---|
| Word-shape and function-word TF-IDF views; view weights 1.0 / 0.7 / 0.5 / 0.5 | `src/features.py`, `configs/experiments/four_view*.yaml` | yangkuangou, "Name That LLM: style-aware char n-grams (CV 0.384)", Kaggle; Nishant Dahal, "Two-stage LoRA part two", Kaggle |
| Style features (curly apostrophes, em-dashes, punctuation rates) | `src/features.py` (StyleFeatures) | Kaggle discussion 751802 ("Logistic Regression with Style Features") |
| Softmax of LinearSVC decision scores as probabilities; log-space (geometric) blending | `src/models.py`, `src/blend.py` | Nishant Dahal, "Two-stage LoRA part two", Kaggle |
| Sinkhorn class balancing; partial balancing strength | `src/blend.py` | Nishant Dahal, "Two-stage LoRA part two"; "NTL Atlas V9" (ozertuu), Kaggle |

## External datasets
Extra training passages, all public on Kaggle (competition rule 2.6). They are used only in the
training part of each fold (see `docs/data.md`). Accessed December 2026.

**Our changes, applied to all of them (CC BY 4.0 asks us to state these):** we combine the datasets,
remove duplicate passages by exact text, drop passages whose prompts are close to our validation or
holdout prompts, map label column names to `model`, and reweight classes. We do not edit any passage text.

| Dataset (Kaggle title) | Author (Kaggle user) | Version | License | What it adds |
|---|---|---|---|---|
| [Name That LLM Extra API Passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages) | seyitkaangunes | v1 | CC BY 4.0 | 4,998 Claude passages (5 labels) on 1,000 new prompts; also the prompt bank g0000–g0999 that most other sets reuse |
| [Name That LLM extra GPT and Gemini generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations/versions/2) | abdullah1afify | v2 | CC BY 4.0 | 1,033 GPT/Gemini passages (8 labels), 220 prompts |
| [Name That LLM free-proxy generations](https://www.kaggle.com/datasets/dophuchung/ntl-proxy-generations) | dophuchung | v1 | CC BY 4.0 | 1,029 GPT/Gemini passages (7 labels), 80 prompts, several reasoning settings |
| [NTL free-proxy GPT and Gemini generations](https://www.kaggle.com/datasets/lucasboesen/ntl-free-proxy-generations/versions/7) | lucasboesen | v7 | CC BY 4.0 | 4,255 GPT/Gemini passages (8 labels), 952 prompts |
| [nlm-matched-clean](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2) | dhruvtibarewal | v2 | MIT (compilation); upstream licenses apply to each row, see `src` | All 18 labels: 24,443 rows (`nlm_matched_clean.parquet`) and 37,252 rows (`nlm_pool_v2.parquet`), deduplicated and filtered from 15 public datasets (listed below) |

We train only on `nlm_pool_v2.parquet` from nlm-matched-clean. The other four datasets are credited
because the pool contains many of their passages (99% of seyitkaangunes, 94% of dophuchung, 77% of
abdullah1afify, 21% of lucasboesen) and because their prompt banks shaped it.

**Upstream sources credited through these datasets**
- Prompts: seyitkaangunes prompt bank (CC BY 4.0), used by abdullah1afify, dophuchung and lucasboesen.
  lucasboesen's "prompt bank v2" batches also use prompts from
  [lxdlxdlxd/ntl-synth-generations-v1](https://www.kaggle.com/datasets/lxdlxdlxd/ntl-synth-generations-v1),
  [arxitekton/ntl-claude-gen-v1](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1) and maniceet's
  OpenRouter/OpenAI generations (all CC BY 4.0).
- nlm-matched-clean is compiled from these datasets, as its author lists them (all on Kaggle):
  willrice/name-that-llm-openrouter-harvest, seyitkaangunes/ntl-extra-api-passages,
  lxdlxdlxd/ntl-synth-generations-v1, prvsiyan/prvsiyans-extended-name-that-llm-dataset,
  michaelsemenoff/ntl-own-extra-v1, alperen5252525/ntl-vertex-gemini-proxy-gpt-generations,
  sunny114514/ntl-mega-corpus, ziyuzhou1207/ntl-zz-proxy-generations, dophuchung/ntl-proxy-generations,
  haileycheng/name-that-llm-same-prompt-passages, lucasboesen/ntl-free-proxy-generations,
  kaplinskiy/ntl-gpt-proxy-passages, prvsiyan/ntl-own-prompt-generations-v1, abdullah1afify/ntl-generations,
  keshavatearth/ntl-gpt-new-prompts-v1; plus ~1.1k passages the author generated through the Kaggle
  Benchmarks model proxy (`src = own_gen`). Upstream licenses apply to their rows. Most are CC BY 4.0, so we
  credit each of them in the paper's data section as a group, with this list.

**Paper reference format** (one per dataset):
> seyitkaangunes. *Name That LLM Extra API Passages* (v1) [Data set]. Kaggle, 2026.
> https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages. CC BY 4.0.
>
> dhruvtibarewal. *nlm-matched-clean* (v2) [Data set]. Kaggle, 2026.
> https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean. MIT; compiled from the sources listed above.

## Libraries and models
- scikit-learn, pandas, NumPy, SciPy, PyYAML
- PyTorch; Hugging Face Transformers (Wolf et al., 2020, "Transformers: State-of-the-Art Natural Language Processing", EMNLP System Demonstrations)
- DeBERTa-v3-small (`microsoft/deberta-v3-small`, MIT license): He, Gao and Chen, 2023, "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing", ICLR

- BERT-tiny (`prajjwal1/bert-tiny`, used in Joyce's Model 1.0): Turc et al., 2019, "Well-Read Students Learn Better: On the Importance of Pre-training Compact Models", arXiv:1908.08962; Bhargava, Drozd and Rogers, 2021, "Generalization in NLI: Ways (Not) To Go Beyond Simple Heuristics", Insights from Negative Results in NLP
- LoRA (Joyce's BERT-tiny comparison): Hu et al., 2022, "LoRA: Low-Rank Adaptation of Large Language Models", ICLR

## AI assistance
Per the proposal, substantial AI-generated code is marked in the source. The
initial project scaffold (`src/`, `tests/`, `configs/`) was drafted with Claude
and reviewed by us.
