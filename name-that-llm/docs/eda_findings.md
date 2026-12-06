# EDA findings (official training data)

Summary of what we learned from exploring `train.csv`. Sources: Vincent's EDA
notebook (Nov 11; `notebooks/01_eda_vincent.ipynb`: source of the typography, word-choice,
length-variance, prompt-clustering and row-split findings), Joyce's data-audit
notebook (Nov 9; `notebooks/01_eda_audit_joyce.ipynb`: structure, coverage, length),
and the baseline runs in `results/experiments.csv`. Each finding lists what it
means for the model.

## Structure

| Finding | Implication |
|---|---|
| 2,699 passages, 18 models, 150 prompts. No missing values or duplicates. | No cleaning needed. |
| Every prompt has exactly one passage from each model (149 prompts × 18, plus `p002` with 17: Claude Fable 5's passage is missing). | Rows from one prompt are strongly related, so **folds must be grouped by `prompt_id`**. |
| Classes are balanced: 150 per model (Claude Fable 5: 149). | Class weights do nothing in training. The metric is still balanced accuracy because test counts per model differ. |
| A constant predictor scores exactly 1/18 = 0.056 balanced accuracy, whatever the class frequencies. | The majority baseline is a floor, not an informative comparison. |
| Labs: GPT 5 models, Claude 5, Gemini 4, GLM 2, Kimi 1, Qwen 1. | Siblings within a lab are the hard part; this motivates the hierarchical (lab → model) experiment. |
| The provided `test.csv` has only 3 rows; the real test set (~4,000 rows) is hidden in Kaggle's rerun. | We can't check train/test distribution shift directly. |

## Length

| Finding | Implication |
|---|---|
| 36–274 words, median 101, middle half 64–157. 18 passages have < 40 words and 23 have > 250, outside the brief's 40–250. | Don't filter by length; the test set probably has the same loose range. |
| Prompt explains only ~5% of length variance; models differ by ~10% in mean relative length. | Length is a weak feature. Accuracy by length bucket is still worth reporting in error analysis. |

## Typography and style (% of passages containing the character)

| Signal | Pattern |
|---|---|
| Em-dash `—` | Claude 63–83%, GLM ~80%, Kimi 52%, GPT 9–37%, Gemini and Qwen ~0–3% |
| Curly apostrophe `’` | GPT 42–53%, Kimi 32%, Qwen 29%, Gemini 6–31%; Claude and GLM 0% |
| Semicolon `;` | GPT, Kimi and Opus 5 high (50–60%); Claude Opus 4.6 low (15%) |

Typography separates **labs** well but is nearly identical **within** a lab.
Caveat for the paper: typographic habits may reflect the organisers' API or
decoding settings, not only the model.

## Word choice

Top word features per model mix style (`—`, `’`, `; `) with topic-like
vocabulary (Gemini: "profound", "cosmic", "void"; Qwen: "luminous",
"turning"). Some of that vocabulary may not carry over to unseen prompts;
grouped CV measures exactly that.

## Errors of the first baselines

- Lab accuracy ~0.70, model accuracy ~0.33: roughly half of all errors pick a sibling from the right lab.
- Worst confusions: Gemini 3.6 / 3.7 / 3.8 Flash with each other; GPT-5.6 Sol / Terra / Luna with each other; GLM-5.3 vs GLM-5.3-flash.
- Public notebooks report the same pairs (GLM-5.3 vs Flash, Gemini 3.7 vs 3.8 Flash) as unsolved even at 0.63+ leaderboard scores.

## Prompt structure (tested, use with care)

- Clustering passages by topic recovers the prompts almost exactly (ARI 0.93).
- Hard "one passage per model per prompt" assignment raised CV from 0.33 to 0.42, but public notebooks report it **lowers** the leaderboard score; the test set likely doesn't have exactly one passage per model per prompt.
- Softer versions (topic-centred features, partial class balancing) do help on the leaderboard. See `docs/public_notebooks.md`.

## Row-split vs grouped CV

The same word+char SVM scores **0.132** with a row-split StratifiedKFold but
**0.326** with prompt-grouped folds. With a row split, the other 17 passages
of a validation passage's prompt are in training, all from *other* models,
so the prompt's topic words point to the wrong answer. Row splits are
pessimistic here, not optimistic: either way they are the wrong estimate.
