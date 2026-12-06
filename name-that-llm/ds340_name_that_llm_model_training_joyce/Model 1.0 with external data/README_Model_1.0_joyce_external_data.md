# Model 1.0 \| External data

[Open DS340\_Model\_Training\_1.0\_joyce\_external\_data.ipynb in Colab](https://colab.research.google.com/drive/1YLEwqC_AZE_M5UfcbYm8UAxC4FglS-Hm). The saved model was trained on 2,699 official passages and 24,443 cleaned external passages. **Change the first code cell to `MODE = "predict_external"` to try it immediately.** The notebook default, `MODE = "predict_external"`, starts the full training comparison.

## Predict with the saved external model

1. Download [DS340\_joyce\_external\_results.zip](https://drive.google.com/file/d/1yrPo3p1QmS26z3rCgEpN64ku9X3BNxXf/view?usp=drivesdk). Keep it zipped. This is the only input file for this mode.  
2. In the first code cell, set `MODE = "predict_external"` and leave `MODEL_ZIP = None`. In **Section 4, Try a passage**, edit the English text in `passages`.  
3. Choose **Runtime → Run all**. At the upload prompt, select **DS340\_joyce\_external\_results.zip**. If the ZIP is already in Colab, you can instead set `MODEL_ZIP` to its full runtime path.  
4. In Section 7, read `predicted_model` for the selected Soft Routing answer. The `flat` and `soft` columns show both routes. The notebook loads the weights from `augmented/external_model.joblib` inside the ZIP.

## Repeat the external-data comparison

1. Keep `MODE = "external"` and use a CPU runtime. Download **train.csv** (or the competition zip, `name-that-llm.zip`) from the [Kaggle competition data page](https://www.kaggle.com/competitions/name-that-llm/data) (you must accept the competition rules), and `nlm_matched_clean.parquet` from the [nlm-matched-clean dataset, version 2](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2). Upload both files directly to the Colab **Files** pane in the working directory (normally `/content`), keeping their original filenames. The notebook extracts `train.csv` from the competition zip if needed, and can download the external file from Kaggle automatically.  
2. Choose **Runtime → Run all**. The notebook fits the same two classifiers with and without external passages, then evaluates both on the original official validation folds and holdout. Section 7 shows the scores and the change in percentage points.  
3. Find the newly exported **DS340\_joyce\_external\_results.zip** in the `ds340_external_v1/` output directory. It contains the final weights, per-passage predictions, split scores and paired holdout results. To resume across runtime resets, mount your own Drive and set `EXTERNAL_OUTPUT` to a persistent folder before running. Use the same output folder to resume the same experiment.

The subfolder also contains `README_External_Data.md` with data-source notes and `nlm_pool_v2.parquet`, a larger reference dataset. The external training run uses the 24,443-row `nlm_matched_clean.parquet`.

**Reference result.** With external data, Soft Routing reached 43.59% five-fold mean balanced accuracy and 42.96% holdout accuracy (232/540).

## Official-only modes in this notebook

The `train` and `predict` modes reproduce the earlier official-only workflow. For `predict`, use [DS340\_Models\_and\_Results\_joyce.zip](https://drive.google.com/file/d/1DW3lYvn7TFWhN0SDp88I5QxR6SZ2sI8z/view?usp=drivesdk). For `train`, use the official training data and set `RUN_ENCODERS = True` for the full 19-configuration comparison. This mode writes `DS340_run.zip`. The external-data experiment uses `external` and `predict_external`.