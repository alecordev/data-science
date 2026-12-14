# AGENTS.md

A personal collection of sample datasets, data science learning notebooks and reusable snippets. It is **not** a package or application: there is no build, test suite, linter config, CI or shared library. Most scripts and notebooks are independent.

> The notes on paths and compatibility below come from reading the code, not from running it (last reviewed 2026-11-29). "Saved error" means that error is stored in a notebook's cell output.

## Recording insights (required)

**In every interaction with a human**, record any data science knowledge, insight or technical answer in [`INSIGHTS.md`](INSIGHTS.md) at the repo root. Do this as part of answering, without waiting to be asked.

- **Include only the knowledge:** concepts, explanations, technical answers and findings.
- **Leave out** suggestions, recommendations or comments about this repo, such as its files, code, problems, possible changes or offers of further work. Also leave out task status and conversation details.
- Where an answer mixes the two, keep the general knowledge and reword it so that it stands on its own, without referring to the repo or the conversation.
- Keep caveats that affect accuracy, such as whether a figure was measured or comes from general knowledge.
- Give each topic its own `##` section and add it to the contents list. If a topic is already covered, update or correct that section instead of duplicating it.
- If an interaction produces no new data science knowledge, leave the file unchanged.

## Git and GitHub identity (required)

When running `git` or `gh` commands, always act as the repo owner using the credentials already configured on the machine (git `user.name`/`user.email`, the active `gh` login). Do not set or switch to any other user, author, token or account, and do not override identity with `-c`, `--author` or environment variables.

## Layout

| Path | Contents |
|---|---|
| `data/` | Shared sample datasets (CSV) |
| `notebooks/` | Learning notebooks: forecasting, sklearn, Dask, plotting |
| `src/` | Python snippets, grouped by topic or library |
| `aigenerated/` | AI-generated PyTorch examples (CPU), set up as a [uv](https://docs.astral.sh/uv/) project: `iris_pytorch.py` (3 classes, the starting point) and `pima_pytorch.py` (binary, missing values, early stopping, metrics, logistic regression baseline) and `embedding_pytorch.py` (contrastive text embedding trained on IMDB plot keywords, with recall@k / nDCG@k and a TF-IDF baseline). Run `cd aigenerated && uv run <script>.py` |
| `infra/research/` | Docker JupyterLab environment, plus notebooks that live in its mounted home |
| `requirements.txt` | Dependencies for older work (see [Environments](#environments)) |
| `README.md` | Short description and links to external dataset sources |
| `INSIGHTS.md` | Data science knowledge and technical answers (see [Recording insights](#recording-insights-required)) |

Several notebooks are large because of saved outputs (up to 24 MB), as is `serialized_model.json` (18 MB). **Do not read these files whole.** Extract the cell sources instead:

```bash
python3 -c 'import json, sys
for c in json.load(open(sys.argv[1]))["cells"]:
    print("---", c["cell_type"]); print("".join(c["source"]))' "notebooks/Cheatsheet.ipynb"
```

Many notebook filenames contain spaces, so quote paths.

## Datasets (`data/`)

Row counts exclude the header. The repo does not record sources or licences.

| File | Rows × cols | Description and target | Things to know |
|---|---|---|---|
| `iris.csv` | 150 × 5 | Classification: `Species` (string) | Columns `SepalLengthCm` … `PetalWidthCm`, no ID column |
| `titanic.csv` | 156 × 12 | Classification: `Survived` | Small sample. Gaps in `Age`, `Cabin`, `Embarked` |
| `titanic2019.csv` | 1309 × 21 | Titanic with extra `*_wiki` and related columns | `Survived` is blank in 418 rows and stored as a float. Several sparse columns |
| `pima-indians-diabetes.csv` | 768 × 9 | Classification: `Outcome` | Zeros appear in measurements such as `Insulin`; they probably mean missing values |
| `spam.csv` | 5572 × 5 | SMS spam: label `v1` (4825 ham, 747 spam), text `v2` | Three extra unnamed columns |
| `HousePrices.csv` | 47 × 3 | Regression: `Price (£)` from area and rooms | Column names contain spaces and symbols |
| `imdb-5000-dataset.csv` | 5043 × 28 | Movie metadata (director, cast, budget, gross, genres, score) | `genres` and `plot_keywords` are `\|`-separated |
| `nba_2013.csv` | 481 × 31 | NBA player statistics, 2013–14 season | Uses `NA` for missing values |
| `airline-passengers.csv` | 144 × 2 | Monthly passengers: `Month`, `Passengers` | Same values as `air-passengers.csv` |
| `air-passengers.csv` | 144 × 3 | The same series as `unique_id`, `ds`, `y` | Nixtla / StatsForecast format |
| `food/food.csv` | 456,548 × 9 | Weekly food demand: target `num_orders` | About 18 MB. Join on `center_id` and `meal_id` |
| `food/fulfilment_center_info.csv` | 77 × 5 | Lookup keyed by `center_id` | |
| `food/meal_info.csv` | 51 × 3 | Lookup keyed by `meal_id` (category, cuisine) | |

`data/sklearn/` holds CSV exports of the Boston (506 × 14), breast cancer (569 × 31), diabetes (442 × 11), iris (150 × 5) and wine (178 × 14) toy datasets, each with a `target` column. `sklearn_datasets.py` generates them into the **current directory**. It uses `load_boston`, so it needs scikit-learn < 1.2.

Other data next to code: `src/examples/fraud_detection/fraud_detection_data.csv` (80 transactions, target `fraud`; too small for meaningful metrics) and `src/matplotlib/animations/data.csv` (10 x/y points).

## Where to find examples

### `src/`

| Topic | Location (under `src/`) | Notes |
|---|---|---|
| Tensor basics | `examples/calc/` | TensorFlow, PyTorch (manual backprop), Theano |
| Pipelines, grid search, CV | `examples/classification/` | Start with `smallest_xgboost_iris.py` (minimal) or `complete_breast_cancer.py` / `complete_robust_xgb_iris.py` (fuller) |
| Choosing models by false positive / negative rate | `examples/classification/` | `threshold_tweaker_breast_cancer.py`, `finding_best_model_breast_cancer.py`, `another_breast_cancer.py` |
| Model comparison and walkthroughs | `examples/classification/` | `smart.py` (several classifiers), `sklearn_multiclass.py` (scaling, PCA), `synthetic_example.py` |
| SHAP explainability | `examples/classification/` | `shapping.py` (tabular), `shap_sentiment_analysis.py` (text) |
| Regression | `examples/regression/` | Lasso, XGBoost. `xgboost_generic*.py` are templates |
| End-to-end project | `examples/fraud_detection/` | Preprocessing, XGBoost, search, save, infer. Has its own requirements |
| ETL | `examples/etl/` | Prefect **1.x** (`prefect>=1,<2`) and a plain `subprocess` runner |
| Hugging Face | `examples/huggingface/` | Summarisation, chat, financial sentiment, GPT-2, NER, Stable Diffusion (needs CUDA) |
| NLP | `examples/nlp/` | NLTK, spaCy, synonyms and NER, Keras IMDB MLP/CNN. `spacy/ner.py` and `synonyms_and_ner.py` overlap |
| Miscellaneous | `examples/misc/` | Iris classifiers, Prophet, SciPy linear algebra and regression, cosine similarity, a regression trading signal |
| From scratch | `from_scratch/linear_regression.py` | NumPy implementation compared with sklearn |
| Keras | `keras/` | `basic.py`; `keras_iris.py` (k-fold, save, load, infer) |
| PyTorch | `torching/pytorch_for_iris.py` | Class weights, early stopping, k-fold |
| Matplotlib | `matplotlib/` | Subplots, dates, stack plot, VIX regimes, California housing, `animations/` |
| LLM / LangChain | `llm/src/` | Chains, retrieval (FAISS), agents, Tavily search |
| GPT from scratch | `llm/v1/`, `llm/v2/`, `llm/v3/`, `llm/v4/`, `llm/data/` | `llm/README.md` is the overview of all of these, and `llm/DESIGN.md` explains the concepts, design and trade-offs of every version. `v1` to `v4` are independent uv projects (each has a `README.md` and `RUNBOOK.md`): a base text-prediction model plus a chat fine-tune, CPU or CUDA. `v3` is `v2` plus simple RAG: `rag_prep.py` (documents to `rag/chunks.jsonl`), `rag_index.py` (to a git-ignored `rag/rag.sqlite` with vectors, `hash` or `minilm` embedder), `rag_search.py`, `rag_eval.py`, and `inference.py --rag`; `make_sft.py` there adds the grounded prompt format the chat model needs. `v4` is `v3` with a Llama-style model (RoPE, RMSNorm, SwiGLU, grouped-query attention, 1024 context), filtered web data and `eval_chat.py` with `eval_prompts.jsonl` (101 scored prompts; `--code ../v3` scores another version); it has not been trained, and its `train.py` refuses to run without a GPU. `v1` is the small book-corpus version, kept as is; `v2` adds streamed FineWeb-Edu and Wikipedia (`download_web.py`), a ~40M-parameter `gpu_large` preset and public instruction data (`make_sft.py`). `llm/data/` is shared: `synthetic_docs/` (tracked AI-written markdown, `*-ai-generated.md`: 100 short articles plus 70 chapters of five books: communication, thinking, everyday handbook, stories and dialogues, writing) and `synthetic_books/` (those books consolidated by `build_book.py`; not read by the pipelines, to avoid double-counting), `curated_chat/` (tracked, hand-written `.chat` conversations, ~1,000 in 14 files, read by `v2/make_sft.py`; format: `###` starts a block, `U:`/`A:` start turns), plus git-ignored `raw_docs/` (Gutenberg), `web/` and `instructions`. Models, tokens and chat data are git-ignored. Scripts resolve paths from the file, so run from anywhere |
| Embedding model | `llm/embedding_model/` | Own sentence-embedding model trained from scratch (contrastive: sentence↔passage, title↔passage, question↔answer) on `llm/data/`; `prepare.py`, `train.py` (**GPU only**, refuses to run on CPU), `embed.py`, `eval_retrieval.py`. Untrained so far; `v3/rag_index.py --embedder own` uses it. Never train on the dev machine (no GPU) |
| NER API | `models/ner/` | FastAPI and spaCy service, `POST /ner-service` |
| Synthetic data | `synthethic_data_generators/data_generator.py` | Reusable generators: mixed-type frame, classification, regression, imbalanced, overlap, noise |

The `synthethic` spelling is how the directory is named.

For reusable code, start with `data_generator.py`, the pipeline examples, and the training loops in `torching/` and `keras/`. There are no `__init__.py` files, and many scripts do their work at import time, so check for a `__main__` guard before importing one.

### `notebooks/`

| Notebook | Covers |
|---|---|
| `Cheatsheet.ipynb` | Quick reference for sklearn and XGBoost models, parameter search, Graphviz, Plotly. A good starting point |
| `Simple sklearn.ipynb` | NBA data: clustering, linear regression, random forest, web scraping |
| `Food Demand.ipynb` | Demand forecasting with several regressors, charting notes |
| `More Time Series Analysis.ipynb` | Time series analysis and missing-value treatment (remote data) |
| `Time Series Forecasting - {ARIMA,Prophet,anticipy}.ipynb` | One forecasting library each |
| `Dasking.ipynb` | Dask delayed, futures, bags |
| `misc/sklearn.ipynb` | Train/test split, cross-validation |
| `misc/Data Visualizations.ipynb` | Iris plots |
| `misc/Notes.ipynb` | Plotting notes (Matplotlib, Seaborn, Plotly) |
| `misc/Optimization with Pulp.ipynb` | Linear programming |
| `misc/graphviz.ipynb` | Graphviz, call graphs |
| `misc/Ejemplo de ED.ipynb` | Spanish: differential equations, predator–prey |
| `plotting/Plotlying.ipynb` | Plotly, including static images and animations |
| `plotting/Python Data Visualization.ipynb` | Matplotlib tutorial |
| `plotting/Python Visualization.ipynb`, `plotting/Visualizations with Python.ipynb` | Overlapping chart galleries by category (correlation, deviation and so on) |

### `infra/research/.docker/home/`

These are tracked notebooks, despite the hidden parent directory, so searches that skip hidden files will miss them.

- Forecasting: `Prophet Example.ipynb` (writes `serialized_model.json`), `NeuralProphet Example.ipynb`, `Statsforecast Example.ipynb`
- Transformers: `NER with BERT.ipynb`, `Twitter Classification - roberta-base-sentiment.ipynb`, `distilbert-base-uncased-finetuned-sst-2-english.ipynb`, `distilroberta-finetuned-financial-news-sentiment-analysis.ipynb`

## Environments

There is no single environment for the whole repo, and the dependency sets conflict. Use a separate virtualenv for each area.

| Requirements file | For | Notes |
|---|---|---|
| `aigenerated/pyproject.toml` + `uv.lock` | The `aigenerated/` examples | Managed by uv; installs CPU-only PyTorch |
| `requirements.txt` | Older work | Mixes 2021-era pins (pandas 1.2.4, scikit-learn 0.24.1, fbprophet 0.6) with newer ones (keras 3.7.0). Don't expect it to install cleanly. It lists `pytorch`, but the pip package is `torch` |
| `infra/research/requirements.txt` | Docker research environment | Unpinned. torch, tensorflow, spacy and nltk are commented out, so notebooks that need torch or TensorFlow need it added |
| `src/llm/requirements.txt` | LLM snippets | Pinned. Lists both `faiss-cpu` and `faiss-gpu`; normally pick one. The code also imports `langchain_community`, `langchain_text_splitters`, `langchain_core` and `dotenv`, some of which arrive only as dependencies |
| `src/models/ner/requirements.txt` | NER API | The code also needs `python -m spacy download en_core_web_sm` (the local README says `en`) |
| `src/examples/fraud_detection/requirements.txt` | Fraud example | The script also imports matplotlib, scipy and joblib |
| `src/examples/huggingface/requirements.txt` | Hugging Face | Models download on first run |

Many other imports (for example `dask`, `pulp`, `graphviz`, `pywaffle`, `joypy`, `calmap`, `anticipy`) are not listed anywhere. NLTK needs its corpora (`src/examples/nlp/nltk/README.md`). The spaCy snippets under `examples/nlp/` need `en_core_web_md` or `en_core_web_lg`.

LLM snippets read `.env` through `python-dotenv` and use `OPENAI_API_KEY`; Tavily code (`tavily.py`, `agents.py`) also needs `TAVILY_API_KEY`. Calls to OpenAI and Tavily may cost money. Never commit keys.

### Docker research environment

```bash
cd infra/research
docker-compose up --build --force-recreate --no-deps   # JupyterLab on http://localhost:8888
docker-compose down
```

- `.docker/home/` is mounted at `/opt/app/home`, and `data/` is mounted read-only at `/opt/app/home/data`.
- The Hugging Face cache is mounted from `.docker/huggingface/hub` (ignored by git).
- **Local use only.** Compose publishes port 8888 on all host interfaces with Jupyter's token and password disabled. The Dockerfile also enables root SSH with the password `password`; Compose overrides the SSH command and does not publish port 22, but running the image directly starts `sshd`. Don't expose either on an untrusted network. To limit Jupyter to this machine, map the port as `127.0.0.1:8888:8888`.
- There is no `.dockerignore`, so the build context includes everything under `infra/research/`, including any downloaded model cache.

## Running code

Paths are inconsistent. Check how a script finds its files before running it.

| How the path resolves | Files | What to do |
|---|---|---|
| Relative to the script | `src/keras/keras_iris.py`, `src/torching/pytorch_for_iris.py`, `aigenerated/iris_pytorch.py`, `aigenerated/pima_pytorch.py` (reads `data/pima-indians-diabetes.csv`), `aigenerated/embedding_pytorch.py` (reads `data/imdb-5000-dataset.csv`), `src/examples/misc/iris_sklearn.py` (read `data/iris.csv` unless noted) | Run from anywhere |
| Relative to the working directory | `src/examples/fraud_detection/fraud_detection.py`, `src/matplotlib/animations/animate.py` | Run from the script's directory. `animate.py` also needs ImageMagick and ffmpeg |
| Relative to the working directory | `src/examples/misc/sp_linregress.py` (`../../data/HousePrices.csv`) | Run from `src/examples/`: `python misc/sp_linregress.py`. It fails from the script's own directory |
| Local imports | `src/models/ner/src/api.py` | `cd src/models/ner/src && python api.py` |
| Relative to the notebook | `notebooks/Simple sklearn.ipynb` (`../data/nba_2013.csv`) | Works from `notebooks/` |
| Container layout | `Statsforecast Example.ipynb` (`data/air-passengers.csv`) | Works with the Docker mounts |
| GitHub URL | `src/examples/classification/smart.py` | Reads `data/iris.csv` from this repo's `master` branch on GitHub, not the local copy |

Network access is also needed by many notebooks (remote CSVs), the Hugging Face snippets, `shap.datasets`, Keras IMDB, `california_example.py`, `vix_example.py` and `prophet_passengers.py`.

## Known problems

This is archival learning code, and some of it targets old library versions. Treat these as known, and **don't fix them unless asked**.

**Missing or wrong inputs**
- `Food Demand.ipynb` reads `data/food.csv` and its two lookups relative to `notebooks/`. The files are in `../data/food/`.
- `misc/Data Visualizations.ipynb` reads `datasets/Iris.csv`, which is not in the repo. `data/iris.csv` has no ID column, so changing the path may not be enough.
- `xgboost_generic.py` and `xgboost_generic_2.py` expect an `example_dataset.csv` that you supply, with `target_column` and `target_variable` respectively.
- `etl/vanilla.py` and `etl/prefect_subprocess.py` call placeholder scripts (`job*.py`, `process*.py`) that don't exist.
- `iris_sklearn.py` passes `names=` to `read_csv` without `header=0`, so the CSV header is read as a data row.

**Outdated APIs**
- `load_boston` (removed in scikit-learn 1.2): `regression/sklearn_boston.py`, `data/sklearn/sklearn_datasets.py`
- `fbprophet` (now `prophet`): `misc/prophet_passengers.py`, `Time Series Forecasting - Prophet.ipynb`
- `plotly.plotly` (removed in Plotly 4): `plotting/Plotlying.ipynb`
- `pandas.tools.plotting` (now `pandas.plotting`): `misc/Data Visualizations.ipynb`
- `pd.datetime`: `matplotlib/dates101.py`
- `DataFrame.append` (removed in pandas 2.0): `misc/iris_sklearn.py`
- `keras.layers.convolutional` and `keras.layers.embeddings` import paths: `nlp/keras/`
- Theano is no longer maintained: `calc/theano_ex.py`

**Saved errors:** `NeuralProphet Example.ipynb` and the three larger notebooks in `notebooks/plotting/` other than `Plotlying.ipynb`.

## Conventions for changes

- Put new shared datasets in `data/` (use a subfolder for multi-file sets) and add a row to the table above. Record the source and licence.
- Put new snippets under `src/<topic or library>/`, or `src/examples/<task>/`. Keep each one self-contained, with an `if __name__ == "__main__":` guard.
- In new scripts, resolve data paths from the script, not the working directory: `pathlib.Path(__file__).resolve().parents[N] / "data" / "file.csv"`.
- If a snippet needs unusual dependencies, add a `requirements.txt` beside it.
- Clear large notebook outputs before committing new or edited notebooks. Don't bulk-strip existing ones unless asked.
- Scripts often write models and plots into the working directory. `.gitignore` covers `*.png`, `*.pkl`, `*.joblib`, `*.pt`, `*.pth`, `*.keras` and `*.h5`, but **not** GIF, MP4, JSON, CSV or ETL `.txt` outputs, so check `git status` before committing. Because `*.png` is ignored, an image you want to keep needs `git add -f`.
- Update this file when you add, move or remove top-level areas or datasets.
