<!-- AI-assisted: drafted with Claude (Anthropic); reviewed by Vincent Le. -->
# data/ (not committed; each teammate downloads it)

Only this file is tracked by git. Details, checks and usage rules: `docs/data.md`.
Credits and licenses: `docs/citations.md`.

## Competition data
`kaggle competitions download -c name-that-llm -p data`, then unzip here:
`train.csv`, `test.csv`, `sample_submission.parquet`.

## External data (the only external file we use)
Download https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean/versions/2 into `nlm-matched-clean/`:

`kaggle datasets download -d dhruvtibarewal/nlm-matched-clean -p data/nlm-matched-clean --unzip`

The code reads only `nlm-matched-clean/nlm_pool_v2.parquet`. Four other external datasets were checked
on Dec 3 and are not used (see `docs/data.md`); you don't need to download them.
