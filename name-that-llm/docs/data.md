# Data and splits

## Files in `data/` (from Kaggle; gitignored, each teammate downloads them)

| File | Contents |
|---|---|
| `train.csv` | `id`, `prompt_id`, `text`, `model`: 2,699 labeled passages, 150 prompts, 18 models |
| `test.csv` | `id`, `text`: a 3-row public sample. The real ~4,000-row test set only exists in Kaggle's hidden rerun. |
| `sample_submission.parquet` | `id`, `model`: submission format |

Download: `kaggle competitions download -c name-that-llm -p data` (then unzip),
or from the competition's Data tab.

## Splits (`configs/splits.csv`, committed)

| Split | Prompts | Passages | Use |
|---|---|---|---|
| `holdout` | 30 | 540 | Final evaluation **once**, Dec 1 (`src/holdout.py --confirm`). Never for training or tuning before then. |
| folds `0`–`4` | 24 each (120) | 2,159 | 5-fold grouped CV for every experiment |

Made by `python -m src.make_splits` (seed 42): holdout = 30 random prompts;
folds = scikit-learn `GroupKFold(5)` over the remaining prompts. Every fold
contains all 18 models. Any model trained elsewhere (Colab, SCC, Kaggle) must
use this file so all results are on identical splits.

## External data (training folds only)

**Decision (Dec 4): we train only on the cleaned pool, `nlm-matched-clean/nlm_pool_v2.parquet`.**
The four raw datasets below were downloaded and checked on Dec 3, then deleted from `data/` on Dec 4: the pool
already contains most of their passages, and the rest skipped the pool author's cleaning (see rule 5). They
stay credited in `docs/citations.md` because the pool includes their passages. The table and checks below
describe them as they were on Dec 3.

**Exception: Joyce's Model 1.0 external run** (`ds340_name_that_llm_model_training_joyce/`) used the
earlier `nlm_matched_clean.parquet` (24,443 rows; 96% of them are also in the pool), deduplicated against
train but without the per-fold topic filter below. Its CV may therefore be slightly optimistic; it is
reported as-is and marked wherever it appears.

Five public Kaggle datasets were downloaded, each unzipped into its own folder in `data/` (download links in
`data/README.md`; credits and licenses in `docs/citations.md`). All passages are model generations
from new prompts; none of them contains competition text.

| Folder in `data/` | File | Rows | Labels | Prompt-id column | Label column |
|---|---|---|---|---|---|
| `Name That LLM Extra API Passages/` | `ntl_extra_passages_claude.csv` (+ `prompts.csv`) | 4,998 | 5 Claude | `prompt_id` (1,000) | `model` |
| `Name That LLM extra GPT and Gemini generations/` | `ntl_generations.csv` (+ `prompts_used.csv`) | 1,033 | 8 GPT/Gemini | `prompt_id` (220) | `label` |
| `Name That LLM free-proxy generations/` | `ntl_proxy_generations.csv` | 1,029 | 7 GPT/Gemini | `prompt_id` (80) | `label` |
| `NTL free-proxy GPT and Gemini generations/` | `gen_passages.csv` | 4,255 | 8 GPT/Gemini | `prompt_id` (952) | `model` |
| `nlm-matched-clean/` | `nlm_pool_v2.parquet` | 37,252 | all 18 | `prompt_key` (1,912) | `model` (+ `src`) |
| `nlm-matched-clean/` | `nlm_matched_clean.parquet` | 24,443 | all 18 | none | `model` |

### What we checked (Dec 3)
- **No exact copies of `train.csv` passages** in any of the five.
- **Heavy overlap between them.** `nlm_pool_v2.parquet` already contains 99% of the seyitkaangunes
  passages, 94% of dophuchung, 77% of abdullah1afify and 21% of lucasboesen. 96% of
  `nlm_matched_clean.parquet` is also in the pool. Count each passage once: deduplicate by text.
- **Shared prompts.** Most sets reuse the seyitkaangunes prompt bank (`g0000`–`g0999`), so a prompt
  can have passages from several datasets. Group by prompt id across datasets.
- **Unequal labels.** In the pool, per-label counts range from about 1.1k (gemini-3.1-pro-preview) to
  2.8k (gemini-3.8-flash).
- **The pool was already cleaned by its author:** exact and near-duplicate removal, removal of
  any text in the official train set, chat/benchmark-style corpora dropped, and **passages dropped if they
  use a typographic mark their label never uses in train**. Effect: 3.1% of the pool's Gemini passages
  contain an em-dash, compared with 16.9% in the raw lucasboesen set. Two consequences:
  - The filter was computed on the whole official train set, **including our holdout prompts**. It only
    uses which marks each label ever uses, so the leak is small, but it makes the pool look more like train
    than truly new text would. State this as a limitation.
  - The four raw datasets were not filtered. Passages the pool removed are still in them, so mixing raw and
    pool data brings those passages back. Decide this deliberately; see rule 5.
- **Style shift reported by the authors.** Proxy Gemini passages sometimes use em-dashes (train Gemini
  never does), and proxy GPT uses curly quotes more often than train. Generation settings
  (reasoning effort, system prompt) differ from the host's unknown settings.

### Rules for using it
1. External rows go **only into the training part of a fold**. Validation, holdout and all reported
   scores use official rows only. `configs/splits.csv` does not change.
2. Deduplicate by exact text across all five datasets.
3. Drop external prompts that are too similar to any validation or holdout passage (TF-IDF cosine on
   content words; vectorizer fit on external text only). A flagged passage drops its whole external
   prompt group. The threshold is not tuned on accuracy: it is the 95th percentile of each dev
   passage's highest similarity to a passage on a *different* prompt (0.1923, computed on dev only by
   `cross_prompt_threshold` in `src/external.py`). In a label-free simulation on dev it catches 97% of
   single same-prompt passages (81% at the 99th percentile) and wrongly drops under 1% of unrelated
   rows. Limitation: 14% of pool rows have no prompt key and are judged one by one, and external prompts
   may be reworded versions of ours, so a few same-prompt passages may survive.
4. Use per-class sample weights so the 18 classes keep the same total weight.
5. Prefer `nlm_pool_v2.parquet` over `nlm_matched_clean.parquet` (the author calls the matched file an
   earlier, smaller version; only the pool has a prompt id and a source column). **Pool only**: the raw
   sets are not added (decided Dec 4), because they skip the pool's typography filter.
