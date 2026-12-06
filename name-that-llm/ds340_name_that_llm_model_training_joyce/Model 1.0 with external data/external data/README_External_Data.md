<!-- AI-assisted: drafted with Claude (Anthropic); reviewed by Juezhen (Joyce) Xu. -->

&nbsp;

# nlm-matched-clean (local note; this folder is gitignored)

- **Source:** [https\://www\.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2)  
- **Author:** dhruvtibarewal (Kaggle). **Version:** 2\. **Downloaded:** Dec 2026\.  
- **License:** MIT for the compilation. The author says "upstream licences apply to their rows (src column)"; most upstream sets are CC BY 4.0.  
- **Description (summary of the Kaggle page):** 37k deduplicated passages from public Name That LLM generation datasets, written by the 18 competition models with the competition's protocol (one user message, "Write a single paragraph of about N words"). `nlm_pool_v2.parquet` is the current file; `nlm_matched_clean.parquet` is an earlier, smaller version.  
- **Author's cleaning:** exact and near-duplicate removal; removal of any text present in the official train set; chat/trace/benchmark-style corpora dropped; passages dropped if they use a typographic mark that their labelled model never uses in train (we measured: Gemini em-dash share 3.1% here vs 16.9% in raw lucasboesen).

This README was written by us, not by the dataset author. The facts below come from inspecting the files.

## Files

| File | Rows | Columns |
| :---- | :---- | :---- |
| `nlm_matched_clean.parquet` | 24,443 | `text`, `model` |
| `nlm_pool_v2.parquet` | 37,252 | `text`, `model`, `prompt_key` (1,912 prompts), `src` |

All 18 competition labels appear in both. 96% of the matched file's passages are also in the pool.

## Upstream sources (`src` column of the pool, rows)

`small/...` rows appear to be local copies of seyitkaangunes (api), prvsiyan (prv) and lucasboesen (proxy) files; `own_gen` is the author's own proxy generations. willrice\_name-that-llm-openrouter-harvest 10,632 · small/api/ntl\_extra\_passages\_claude.csv 4,926 · lxdlxdlxd\_ntl-synth-generations-v1 4,495 · small/prv/passages\_clean.csv 3,975 · alperen5252525\_ntl-vertex-gemini-proxy-gpt-generations 2,265 · michaelsemenoff\_ntl-own-extra-v1 (4 parts) 2,983 · own\_gen 1,115 · ziyuzhou1207\_ntl-zz-proxy-generations 1,047 · dophuchung\_ntl-proxy-generations 963 · haileycheng\_name-that-llm-same-prompt-passages 916 · small/proxy/gen\_passages.csv 912 · kaplinskiy\_ntl-gpt-proxy-passages 887 · prvsiyan\_ntl-own-prompt-generations-v1 618 · sunny114514\_ntl-mega-corpus (prvsiyan extended, 4 routes) 1,175 · abdullah1afify\_ntl-generations 253 · keshavatearth\_ntl-gpt-new-prompts-v1 90

## Overlap with our other downloads

Already in the pool: 99% of seyitkaangunes, 94% of dophuchung, 77% of abdullah1afify, 21% of lucasboesen passages. No exact copies of `train.csv` passages.