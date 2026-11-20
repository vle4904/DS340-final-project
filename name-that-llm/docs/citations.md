# Citations: ideas adopted from others

Add a row whenever we use an idea from a public notebook, paper or forum post.
Ideas only; we do not copy code (see proposal, "Code Resources").

| Idea | Where we use it | Source |
|---|---|---|
| Word-shape and function-word TF-IDF views; view weights 1.0 / 0.7 / 0.5 / 0.5 | `src/features.py`, `configs/experiments/four_view*.yaml` | yangkuangou, "Name That LLM: style-aware char n-grams (CV 0.384)", Kaggle; Nishant Dahal, "Two-stage LoRA part two", Kaggle |
| Style features (curly apostrophes, em-dashes, punctuation rates) | `src/features.py` (StyleFeatures) | Kaggle discussion 751802 ("Logistic Regression with Style Features") |
| Softmax of LinearSVC decision scores as probabilities; log-space (geometric) blending | `src/models.py`, `src/blend.py` | Nishant Dahal, "Two-stage LoRA part two", Kaggle |
| Sinkhorn class balancing; partial balancing strength | `src/blend.py` | Nishant Dahal, "Two-stage LoRA part two"; "NTL Atlas V9" (ozertuu), Kaggle |

## Libraries and models
- scikit-learn, pandas, NumPy, SciPy, PyYAML
- (planned) Hugging Face Transformers, DeBERTa-v3

## AI assistance
Per the proposal, substantial AI-generated code is marked in the source. The
initial project scaffold (`src/`, `tests/`, `configs/`) was drafted with Claude
and reviewed by us.
