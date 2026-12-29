# Movie Recommendation & Review Sentiment — Academic ML Mini-Project

A set of Jupyter notebooks from an academic mini-project exploring two classic machine-learning ideas side by side: **content-based movie recommendation** with cosine similarity over movie metadata, and **sentiment classification** of review text with Naive Bayes and SVM classifiers.

> **Status:** Academic / learning project. The recommender and the sentiment models are separate notebook experiments — they are not integrated into a single application, and there is no UI or API. Datasets are not included in the repository.

[Project guide and source map](./project.md)

## Approach

```mermaid
flowchart TD
    subgraph Recommender["MovieRecommenderSystem.ipynb"]
        A[TMDB movies + credits CSVs] --> B[Merge & select features<br/>overview · genres · keywords · cast · director]
        B --> C[Build combined 'tags' text<br/>lowercase + Porter stemming]
        C --> D[CountVectorizer<br/>5,000 features, English stop words]
        D --> E[Cosine similarity matrix]
        E --> F[recommend title<br/>top similar movies]
        E --> G[Pickle artifacts]
    end
    subgraph Sentiment["Sentiment notebooks"]
        H[reviews.txt<br/>label + comment] --> I[TF-IDF vectorizer]
        I --> J[Train/test split 80/20]
        J --> K[Multinomial Naive Bayes]
        J --> L[Linear SVM]
        K --> M[Accuracy / report]
        L --> M
    end
```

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

```mermaid
flowchart TD
    A(["Choose a notebook task"]) --> B["Prepare the appropriate data"]
    B --> C{"Finding similar titles?"}
    C -->|Yes| D["Rank tag vectors by cosine similarity"]
    C -->|No| E["Compare review classifiers"]
    style A fill:#164e63,color:#fff,stroke:#0891b2
    style C fill:#fef3c7,color:#78350f,stroke:#b45309
```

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

```mermaid
flowchart TD
    A["Movies and credits"] --> B["Recommendation notebook"]
    B --> C["Tag vectors"]
    C --> D["Cosine similarity rankings"]
    E["Labelled reviews"] --> F["Sentiment notebooks"]
    F --> G["Naive Bayes and SVM"]
    style B fill:#164e63,color:#fff,stroke:#0891b2
```
