# DS340 Final Project Proposal: Name That LLM

*Converted from DS340_Final_Project.pdf (Oct 25, 2026). The PDF is the authoritative version.*

## Team

Team Members: Vincent Le, Juezhen (Joyce) Xu

## Elevator Pitch

We will train classifiers to identify which of 18 frontier language models wrote a short passage,
as part of Kaggle's Name That LLM competition, and investigate which models can be told apart
and what stylistic signals give them away.

## Context

Name That LLM is a Kaggle code competition that runs from October 14, 2026, to January 13,
2027. The task is authorship attribution: given an unlabeled passage, name the model that
wrote it.

 - Candidates: 18 models from six labs: OpenAI, Google, Anthropic, Qwen, ZAI, and
 Moonshot AI. Several labs contribute four or five closely related models.
 - Passages: 40 to 250 words each, answering prompts on philosophy, physics,
 mathematics, biology, computer science, and creative writing.
 - Training data: 2,699 labeled passages written for 150 prompts. The hidden test set has
 about 4,000 passages written for prompts that never appear in training.
 - Evaluation Metric: balanced accuracy (the average per-model recall), so every
 model/class counts equally even though test counts per model differ.
 - Format: submissions are Kaggle notebooks that run with internet off and must finish
 within 9 hours. The public leaderboard uses about 40% of the test set; final rankings use
 the rest after the competition closes.

## Methods

We treat this as 18-class text classification and build up from simple to more expressive models,
always validating on prompts the model has not seen. We plan to:

 1. Set up prompt-grouped evaluation: set aside about 30 of the 150 prompts as a final
 test set we never tune on, and run 5-fold cross-validation on the remaining prompts with
 folds grouped by prompt_id. This mirrors the competition, where test prompts never
 appear in training.
 2. Baseline Models: (1) a majority-class predictor (predict the most common model for all
 passages) and (2) TF-IDF character n-grams (3 to 5 characters) and word n-grams with
 logistic regression (a basic model that captures punctuation, formatting, and word-choice
 habits, especially if it is unique/more frequent in one model compared to the others).
 3. Fine-tuned Transformer: fine-tune a pretrained encoder such as DeBERTa-v3 (a
 BERT-style model) with an 18-way classification head, using class weights so rarer
 models are not ignored.
 4. Hierarchical classifier (if time permits): many errors will likely fall between sibling
 models from the same lab. We will train one classifier to predict the lab, then a separate
 classifier per lab to pick the exact model, and compare it with the flat 18-way model.
 5. Predictability features (if time permits): run each passage through a small open
 language model (ex., GPT-2) and record how predictable each token is. Summary
 statistics of these scores give a signal that does not depend on topic; we will test
 whether adding them to the n-gram model helps.
 6. Ensemble (if time permits) and submission: combine the strongest models, run
 inference in a Kaggle notebook under the competition limits, and submit to the public
 leaderboard.
 7. Demo: a Gradio app where a user pastes a paragraph and sees the predicted model,
 the lab, the top three guesses with probabilities, and the n-gram features that drove the
 prediction.

## Data Source

We will use the competition's labeled data; no new data collection is required.

 - Competition page: https://www.kaggle.com/competitions/name-that-llm
 - Data: https://www.kaggle.com/competitions/name-that-llm/data

The training file has columns id, prompt_id, text, and model. All our experiments use it with
the prompt-grouped splits described above; the hidden test set is used only through leaderboard
submissions.

## Code Resources

 - Libraries: scikit-learn, PyTorch, Hugging Face Transformers and their pretrained
 weights, pandas and Gradio, with their documentation.
 - Kaggle forum and public notebooks: we will read competition discussions and public
 notebooks to learn what others find useful (only the high-level summaries and not the
 actual code). Any idea we adopt from them will be cited in our paper; we will not copy
 other notebook code.
 - Generative AI: we will use ChatGPT and Claude for debugging, explaining library
 behavior, and reviewing code. We may also use it to draft boilerplate, such as data
 loading, training loops, and the Gradio interface; any substantial generated code will be
 marked in our notebooks.
 - Compute: Kaggle notebooks (free weekly GPU quota) and Google Colab. SCC if
 needed.

## What's New

This goes beyond our earlier coursework: instead of generating text with a character-level
model, we classify authorship among 18 closely related neural authors, using transformers and
features from a separate language model.

Our own work will include:

 - The prompt-grouped evaluation pipeline, including a held-out prompt set that is never
 used for tuning.
 - The hierarchical lab-then-model classifier, and a matched comparison against the flat
 classifier if time permits.
 - The predictability-feature extractor and the experiment testing whether it adds signal
 beyond n-grams.
 - Error analysis: which models are confused with which, whether confusion stays within
 labs, and how accuracy changes with passage length.
 - The submission notebook that meets the competition's internet-off, 9-hour constraints,
 and the Gradio demo.

The pretrained transformers, the open language model, and standard libraries are external
components. The experimental design, the hierarchical model, the feature extraction, the
analysis, and the application are ours.

## Plan

| Dates | Work |
|---|---|
| Oct 28 – Nov 6 | Explore the data; build the prompt-grouped splits and held-out prompt set; train majority and n-gram baselines; make a first valid leaderboard submission. |
| Nov 7 – Nov 16 | Fine-tune the first transformer (mainly the encoder); produce per-model recall and a confusion matrix. |
| Nov 17 (TA milestone) | Present n-gram and transformer results on grouped cross-validation (balanced accuracy), a confusion matrix, and a public leaderboard score. |
| Nov 18 – Nov 30 | Hierarchical classifier (if time permits), predictability features from a decoder (if time permits), ensemble (if time permits); passage-length analysis; Gradio demo. Lighter week over Thanksgiving. |
| Dec 1 – Dec 8 | Evaluate once on the held-out prompts; final leaderboard submission; figures, lightning talk and paper. |

The competition closes January 13, 2027, after our deadline, so we will report cross-validation, held-out-prompt, and public leaderboard results rather than a final private-leaderboard rank.

## Proposed Demonstration or Evaluation

We will judge models by how well they identify authors on prompts they have never seen.

 - Main metric: balanced accuracy (same as the competition) on grouped cross-validation,
 on our held-out prompts and on the public leaderboard.
 - Experiment 1 (model progression): majority baseline vs. n-gram model vs. fine-tuned
 transformer (mainly encoder) vs. ensemble, on identical splits.
 - Experiment 2 (hierarchy): flat 18-way classifier vs. lab-then-model classifier, reporting
 both lab-level and model-level accuracy.
 - Experiment 3 (features): n-gram model with and without predictability features.
 - Error analysis: confusion matrix, per-model recall, accuracy by passage length (short
 vs. long), and the n-grams most associated with each model.
 - Reliability: each configuration is run with several random seeds, and we report means
 and spreads so small differences are not mistaken for real ones.
 - Demo: the Gradio app classifies pasted text live, showing its top guesses and the
 features behind them.

## Variations

We will vary:
 1. Features: character n-grams vs. word n-grams vs. both.
 2. Model family: logistic regression vs. fine-tuned transformer, and transformer size (small
 vs. base) if compute allows.
 3. Structure: flat 18-way classification vs. hierarchical lab-then-model classification.
 4. Extra signal: with vs. without predictability features from an open language model.
 5. Class imbalance: class-weighted vs. unweighted training.

If time allows, we will also truncate passages to fixed lengths to measure how much text is
needed to identify each model. Together, these show which components matter for telling
closely related models apart.
