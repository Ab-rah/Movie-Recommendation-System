# Movie-Recommendation-System · Project guide

A set of Jupyter notebooks from an academic mini-project exploring two classic machine-learning ideas side by side: **content-based movie recommendation** with cosine similarity over movie metadata, and **sentiment classification** of review text with Naive Bayes and SVM classifiers.

[Open the README](./README.md)

## How the pieces fit together

The recommender combines film metadata into tags and compares their vectors. Sentiment models instead learn review labels. A title without metadata and a review containing unseen terms require different evaluation cases.

## Workflow and verification

Choose a notebook task. Prepare the appropriate data.

| Decision | Yes | No |
| --- | --- | --- |
| Finding similar titles? | Rank tag vectors by cosine similarity | Compare review classifiers |

### Suggested check

For one known title, inspect its neighbours for accidental self-matches. Compare SVM and Naive Bayes on the same held-out reviews. Similarity rankings and classification accuracy answer different questions.

## Source map

| Directory | Files |
| --- | --- |
| `.` | [MovieRecommenderSystem.ipynb](./MovieRecommenderSystem.ipynb) · [SentimentAnalysisNaiveBayes.ipynb](./SentimentAnalysisNaiveBayes.ipynb) · [SentimentAnalysisSVM.ipynb](./SentimentAnalysisSVM.ipynb) · [cosine_similarity.py](./cosine_similarity.py) |
