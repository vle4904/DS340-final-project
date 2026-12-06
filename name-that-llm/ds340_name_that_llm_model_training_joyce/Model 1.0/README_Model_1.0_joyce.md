# Model 1.0 | Official data

[Open DS340_Model_Training_1.0_joyce.ipynb in Colab](https://colab.research.google.com/drive/1aBDEAwjLYk2zV982KYOgRqWvck-TTj4Q). This is the original notebook. It predicts which of 18 models wrote an English passage. Its default is `MODE = 'predict'`.

## Predict with the saved model

1. Download [DS340_Models_and_Results_joyce.zip](https://drive.google.com/file/d/1DW3lYvn7TFWhN0SDp88I5QxR6SZ2sI8z/view?usp=drivesdk) from this folder. Keep the ZIP intact.
2. Open the notebook on a CPU runtime. Keep `MODE = 'predict'` in the first code cell. In **Identify the Model That Wrote a Passage**, replace the sample in `passages` with your own English text.
3. Choose **Runtime → Run all**. When the upload prompt appears, select **DS340_Models_and_Results_joyce.zip**.
4. Read `predicted_model` in the two result tables. The first uses the Flat classifier, the second uses the hierarchical classifier. To try another passage in the same session, edit and rerun the passage cell.

The ZIP contains the saved weights (`best.joblib` and `hierarchy.joblib`) and the validation scores (`cv.csv`) that this notebook loads.

## Retrain on the official data

1. Set `MODE = 'train'`. The notebook can download the verified training CSV automatically. To use the folder copy instead, download [name-that-llm.zip](https://www.kaggle.com/competitions/name-that-llm/data), extract **train.csv**, and upload that CSV to the Colab **Files** pane in the working directory (normally `/content`) before running the cells.
2. Leave `RUN_ENCODERS = False` for the linear classifiers. Set it to `True` to also run the BERT-tiny Frozen Encoder, Full Fine-tuning and LoRA comparisons. Colab downloads the pinned BERT-tiny checkpoint for this option. A GPU is recommended for the encoder runs.
3. Choose **Runtime → Run all**. The notebook checks the training CSV, writes the helper modules, trains the models, and downloads **DS340_run.zip** at the end. You can supply that new ZIP in a later `predict` run.

**Reference result.** Using only the official data, Flat had the highest five-fold mean balanced accuracy (35.09%) and identified 192 of 540 holdout passages (35.56%). Soft Routing identified 209 of 540 (38.70%).
