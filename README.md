# Movie Recommendation & Review Sentiment — Academic ML Mini-Project

A set of Jupyter notebooks from an academic mini-project exploring two classic machine-learning ideas side by side: **content-based movie recommendation** with cosine similarity over movie metadata, and **sentiment classification** of review text with Naive Bayes and SVM classifiers.

> **Status:** Academic / learning project. The recommender and the sentiment models are separate notebook experiments — they are not integrated into a single application, and there is no UI or API. Datasets are not included in the repository.

[Project guide and source map](./project.md)

## Implementation notes

The recommender combines several metadata fields before vectorisation. The cosine matrix relates titles to other titles. The two review notebooks predict labels, so their evaluation requires held-out reviews rather than a list of neighbouring titles.

[Inspect MovieRecommenderSystem.ipynb](./MovieRecommenderSystem.ipynb)

## Approach

![Movie-Recommendation-System — Approach](docs/diagrams/readme-1.png)

[Open full-size diagram](docs/diagrams/readme-1.png) · [Mermaid source](docs/diagrams/readme-1.mmd)

### Content-based recommender

- Merges the TMDB 5000 movies and credits datasets on title
- Extracts genres, keywords, top-3 cast members, and director from the JSON-like metadata columns, and combines them with the plot overview into a single `tags` field
- Normalises text (lowercasing, removing spaces inside names, Porter stemming)
- Vectorises with `CountVectorizer(max_features=5000, stop_words="english")` and computes pairwise cosine similarity
- `recommend(movie)` returns the most similar titles; the processed dataframe and similarity matrix are saved as pickle files for later use in an app

### Sentiment analysis

- Loads a tab-separated reviews file (label + comment)
- TF-IDF features with English stop-word removal
- Compares Multinomial Naive Bayes (`SentimentAnalysisNaiveBayes.ipynb`) against a linear-kernel SVM (`SentimentAnalysisSVM.ipynb`) on an 80/20 split, reporting accuracy (and a classification report for the SVM)
- Trained models and vectorizers are saved as pickle files

`cosine_similarity.py` is a minimal standalone illustration of `CountVectorizer` + cosine similarity on two toy sentences.

## Workflow and verification

![Movie-Recommendation-System — Workflow and verification](docs/diagrams/readme-2.png)

[Open full-size diagram](docs/diagrams/readme-2.png) · [Mermaid source](docs/diagrams/readme-2.mmd)

**Suggested check** — For one known title, inspect its neighbours for accidental self-matches. Compare SVM and Naive Bayes on the same held-out reviews. Similarity rankings and classification accuracy answer different questions.

## Tech stack

- Python, Jupyter / Google Colab
- pandas, NumPy
- scikit-learn (CountVectorizer, TfidfVectorizer, cosine similarity, Naive Bayes, SVM)
- NLTK (Porter stemmer, stop words)

## Setup

```bash
pip install pandas numpy scikit-learn nltk jupyter
```

The datasets are **not** in this repository. Before running the notebooks, place these files alongside them:

- `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` (TMDB 5000 dataset) for the recommender notebook
- `reviews.txt` (tab-separated label + comment) for the sentiment notebooks

Then open the notebooks in Jupyter or Colab and run the cells top to bottom. Notebooks were authored in Colab, so a couple of cells reference Colab file upload.

## Project structure

```text
.
├── MovieRecommenderSystem.ipynb      # Content-based recommender pipeline
├── SentimentAnalysisNaiveBayes.ipynb # Sentiment: Multinomial Naive Bayes
├── SentimentAnalysisSVM.ipynb        # Sentiment: linear SVM
├── cosine_similarity.py              # Toy cosine-similarity example
└── Basepaper (1).pdf                 # Reference paper for the mini-project
```

## Limitations / notes

- No application layer: recommendations and sentiment predictions are only demonstrated inside the notebooks.
- The stemming helper stems the whole tag string rather than each word, and one cell uses the removed `get_feature_names()` API — expect small fixes on current scikit-learn versions.
- Evaluation is limited to a single accuracy figure per sentiment model; the recommender has no offline quality metric.
- Notebook Colab badges point to a collaborator's copy of the mini-project, reflecting its team/academic origin — credit should be clarified before presenting this as solo work.

## Component architecture

![Movie-Recommendation-System — Component architecture](docs/diagrams/readme-3.png)

[Open full-size diagram](docs/diagrams/readme-3.png) · [Mermaid source](docs/diagrams/readme-3.mmd)
