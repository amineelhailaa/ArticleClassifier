# AG News article classifier

A reproducible, notebook-first project that compares Keras-learned word embeddings with Word2Vec CBOW and Skip-Gram embeddings for four-class news classification.

## Categories

| ID | Category |
| --- | --- |
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

## Setup

Use Python 3.10–3.12 in a virtual environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The source AG News files are not committed. `EDA.ipynb` downloads the public `SetFit/ag_news` train and test splits from Hugging Face automatically on the first run. Alternatively, set `DATASET_URL` in a local `.env` for a host with `train.jsonl` and `test.jsonl`, or place the corresponding CSV files in `Data/raw/`. Each CSV must contain `text`, `label`, and `label_text` columns. `Data/` is intentionally git-ignored because it contains downloaded data and generated models.

## Run the project

Open the notebooks from the project root, and run them in this order:

1. `Notebooks/EDA.ipynb` — inspect the training corpus.
2. `Notebooks/Preprocessing.ipynb` — make stratified train/validation/test arrays, learn the vocabulary from train only, and save the inference vectorizer.
3. `Notebooks/Experiment1_Embedding.ipynb` — train the Keras Embedding + SimpleRNN and LSTM baselines.
4. `Notebooks/Experiment2_Word2Vec.ipynb` — train CBOW and Skip-Gram vectors, then compare frozen and fine-tuned embeddings with both recurrent architectures.
5. `Notebooks/Evaluation.ipynb` — compare all saved models on the same official test split, report accuracy/precision/recall/F1 and confusion matrices, and export the validation-selected model for the app.

Training can take a while. The Word2Vec experiment trains eight classifier configurations; it should only be run after preprocessing has saved `Data/processed/prepared_data.npz`.

## Run the app

After the notebooks have produced `Data/processed/text_vectorizer.keras`, `Data/processed/preprocessing_config.json`, and `Data/results/best_model.keras`:

```powershell
streamlit run app.py
```

The app accepts pasted article text or a `.txt` upload. It applies the same HTML/text normalization as preprocessing and displays the predicted category with all four class probabilities. It reports a clear setup message if the trained artifacts are missing.

## Reproducibility and evaluation

The split and model seeds are fixed in the notebooks. Vocabulary construction and Word2Vec training use training articles only; validation is used for model selection, while the official test set is held for final reporting. The app model is selected by validation performance, not by test performance.