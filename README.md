# 🧭 BookCompass

[![CI](https://github.com/meetkothari-08/bookcompass/actions/workflows/ci.yml/badge.svg)](https://github.com/meetkothari-08/bookcompass/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A book recommender built on the [Book-Crossing dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)
(1.15M ratings from 278k users). The project covers the full workflow: cleaning a messy real-world
dataset, building and comparing recommendation models, evaluating them properly, and putting the best one
into an interactive Streamlit app.

![Discover tab](docs/discover.jpg)

## What the app does

| Tab | Description |
|---|---|
| 🔍 **Discover** | Pick a book you liked and see what its readers also read, with the number of shared readers. |
| ✨ **My Shelf** | Add a few favourite books and get personal recommendations, each with a "because you liked …" reason. An **adventurousness** slider swaps bestsellers for less-read books. |
| 👥 **Book Club** | Find one book that works for 2-4 people with different tastes. |
| 🌌 **Book Galaxy** | A 2-D map of the books where books with the same readers sit close together, grouped into 16 genre-like groups. |
| 🏆 **Top Rated** | Best-rated books using a Bayesian average, so books with only a few ratings don't top the list. |
| 📊 **How it works** | The evaluation results and charts. |

A filter bar (genre, publication year, minimum rating, bestsellers / hidden gems) applies to every list in
the app. Clicking **Details** on any book shows its stats, similar books and an "Add to my shelf" button.

<table>
<tr>
<td width="50%"><img src="docs/galaxy.jpg" alt="Book Galaxy"></td>
<td width="50%"><img src="docs/bookclub.jpg" alt="Book Club"></td>
</tr>
<tr>
<td><img src="docs/details.jpg" alt="Book details"></td>
<td><img src="docs/filters.jpg" alt="Filters"></td>
</tr>
</table>

## Results

Each model recommends 10 books per user. 20% of every user's books were hidden as a test set
(94,948 interactions, 14,039 users). Full table with 95% confidence intervals:
[`reports/RESULTS.md`](reports/RESULTS.md).

| Model | Recall@10 | NDCG@10 | HitRate@10 | Coverage | Tuned parameters |
|---|---:|---:|---:|---:|---|
| **Item-kNN** | **0.104** | **0.089** | **0.255** | **71.9%** | k=10 neighbours, shrink=10 |
| User-kNN | 0.086 | 0.071 | 0.225 | 17.0% | k=200 neighbours, shrink=0 |
| SVD | 0.066 | 0.057 | 0.185 | 15.0% | 256 factors |
| Popularity (baseline) | 0.029 | 0.022 | 0.098 | 0.2% | – |

<p align="center">
  <img src="reports/figures/model_comparison.png" width="85%" alt="Model comparison">
</p>

**Key findings**

1. **Item-kNN is 4x better than recommending the most popular books** (NDCG@10 0.089 vs 0.022) and gets
   57% more correct recommendations than SVD. In the [error analysis](notebooks/01_eda_and_error_analysis.ipynb),
   89% of its correct recommendations were by an author the reader had already read. Series and author loyalty
   are strong in this data, and a small neighbourhood captures them well.
2. **Item-based beats user-based (NDCG@10 0.089 vs 0.071).** Users are a weaker basis for comparison here:
   the median user has only 11 books (45% have fewer than 10), so two users' overlap is often just one or two
   popular titles. User-kNN also leans toward bestsellers, because books read by many neighbours collect the
   most votes, and it recommends only 17% of the catalogue compared with 72% for Item-kNN.
3. **SVD is less accurate but still useful.** Its factors describe broader taste, which works better for
   finding common ground in Book Club and for drawing the Book Galaxy map.
4. **Popular is not the same as good.** The most-read book, *Wild Animus*, was a free promotional giveaway
   and averages 4.1/10. Popularity and average rating are slightly negatively correlated (Spearman −0.10).
5. **Less mainstream recommendations can be cheap.** With adventurousness 0.3, Item-kNN keeps 94% of its
   recall. User-kNN and SVD even *improve*: User-kNN's recall rises 7% (0.086 → 0.093) and its coverage
   goes from 17% to 26%, which confirms its popularity bias.
6. **More history means better recommendations.** NDCG@10 for Item-kNN goes from 0.06 for users with fewer
   than 10 books to 0.21 for users with 50 or more.

## How it works

### 1. Data cleaning ([`data.py`](src/bookcompass/data.py))

The raw data has several problems, each handled in a separate step:

| Problem | Fix |
|---|---|
| 3 rows where the author is stuck to the title and every column is shifted | shifted back |
| Broken characters (`cÃ¡liz` instead of `cáliz`) and HTML codes (`&amp;`) | re-decoded / unescaped |
| Publication years of 0 or after 2006, ages of 0 or 244 | set to missing |
| 118k ratings (10%) for ISBNs that are not in the books table | dropped |
| The same book listed under many ISBNs (paperback, hardcover, reprints) | merged into one *work* by normalised title + author (271k ISBNs → 235k works) |
| Half of all books and users have only one rating | kept users with ≥ 5 books and books with ≥ 10 readers |

Result: 476,759 interactions between 14,039 users and 14,679 books.

**Implicit feedback.** 62% of ratings are 0, which means "interacted, but didn't rate". Instead of
throwing these away, every interaction is treated as a sign of interest and the task becomes ranking books,
evaluated with ranking metrics (Recall, NDCG) instead of rating-prediction error.

### 2. Models ([`models/`](src/bookcompass/models))

| Model | Idea |
|---|---|
| Popularity | Recommend the most-read books to everyone. The baseline to beat. |
| Item-kNN (item-based CF) | Two books are similar if the same people read them (cosine similarity, with a small "shrink" term so pairs with few shared readers count less). A user's score for a book is the sum of its similarities to the books they have read. |
| User-kNN (user-based CF) | The same idea from the other side: two users are similar if they read the same books. Find the 200 most similar users and score each book by the summed similarity of the neighbours who read it. |
| SVD | Factorise the user × book matrix with truncated SVD (scikit-learn). Each book gets a vector of 256 numbers, and a user's scores are their row projected into that space and back. |

New users need no retraining: the app builds a one-row matrix from the books you pick and scores it.

### 3. Evaluation ([`evaluation.py`](src/bookcompass/evaluation.py), [`experiments.py`](src/bookcompass/experiments.py))

- Random 20% of each user's books held out for testing (the data has no timestamps, so a time-based split is not possible).
- Hyperparameters tuned by grid search on a separate validation split taken from the training data.
- Metrics: Precision, Recall, NDCG and HitRate at 10, plus catalog coverage (share of books that ever get recommended).

### 4. App features

- **Adventurousness** ([`rerank.py`](src/bookcompass/rerank.py)): the top 100 candidates are re-scored as
  `(1 − a) × relevance + a × (1 − popularity)`. The cost of each setting was measured offline
  (chart below) and is shown under the slider.
- **Book Club**: each member's scores are turned into percentile ranks. The "least misery" strategy picks
  the book whose *lowest* percentile across members is highest; "average" uses the mean. Books with a low
  Bayesian rating are excluded.
- **Book Galaxy** ([`galaxy.py`](src/bookcompass/galaxy.py)): 64-factor SVD book vectors → t-SNE to 2-D for
  plotting, and k-means (16 clusters) to group them. The first SVD factor is dropped first: it correlates
  0.94 with the number of readers, so it measures popularity rather than taste. The clusters were then given
  genre labels by hand, by reading each cluster's most-read titles (e.g. "Fantasy & Sci-Fi",
  "Spy & Techno-Thrillers"). Three clusters are genuinely mixed and are labelled "Mixed: …".
- **Filters**: each filter builds a True/False mask over all books, and every list removes books outside
  the mask before picking its top 10.
- **Top Rated**: Bayesian average `(v·R + m·C) / (v + m)`, where v is a book's number of ratings, R its
  mean rating, C the mean over all books and m = 50.

<p align="center">
  <img src="reports/figures/serendipity_tradeoff.png" width="90%" alt="Adventurousness trade-off">
</p>

## Running it

```bash
git clone https://github.com/meetkothari-08/bookcompass.git
cd bookcompass
python -m venv .venv
source .venv/bin/activate        # Windows (CMD): .venv\Scripts\activate.bat
pip install -e ".[app,dev]"
streamlit run app.py
```

The cleaned data (~2.4 MB) is committed, so the app, tests and experiments work straight after cloning.
The raw CSVs are only needed to re-run the cleaning step (see [`data/README.md`](data/README.md)).

| Command | What it does |
|---|---|
| `make data` | raw CSVs → cleaned data in `data/processed/` |
| `make experiments` | tune and evaluate the models → `reports/` (~4 min) |
| `make tradeoff` | measure the adventurousness trade-off (~2 min) |
| `make galaxy` | rebuild the Book Galaxy map (~1 min) |
| `make app` | start the Streamlit app |
| `make test` | run the tests (pytest) |
| `make notebook` | re-run the EDA notebook |

## Project structure

```
├── app.py                        Streamlit app
├── src/bookcompass/
│   ├── config.py                 paths and settings
│   ├── data.py                   data cleaning pipeline
│   ├── models/                   popularity.py, itemknn.py, userknn.py, svd.py (+ base.py, the shared interface)
│   ├── evaluation.py             train/test split and metrics
│   ├── experiments.py            hyperparameter tuning, model comparison, trade-off study
│   ├── rerank.py                 adventurousness re-ranking
│   ├── galaxy.py                 Book Galaxy map (t-SNE + k-means)
│   └── recommender.py            functions used by the app (search, recommend, Book Club, ...)
├── notebooks/
│   └── 01_eda_and_error_analysis.ipynb   data exploration + why Item-kNN wins
├── reports/                      results tables and figures (generated)
├── data/
│   ├── raw/                      original CSVs (not in git)
│   └── processed/                cleaned data (in git)
├── tests/                        pytest tests
└── docs/                         screenshots
```

## Limitations and future work

- **No timestamps**, so the evaluation can't simulate "predict the next book". A random split is a bit
  optimistic for book series (book 3 can be in training while book 2 is in the test set).
- **Cold start.** Books with fewer than 10 readers are removed, so they can never be recommended. Using
  content features (author, publisher, title) could help.
- **Book Club is not evaluated offline**, because the dataset has no real groups.
- **Old data.** The ratings are from 2004, mostly from North American and European readers.
- Possible next steps: combine Item-kNN and SVD scores, and try other models such as ALS.

## Acknowledgements

Dataset: Cai-Nicolas Ziegler, Book-Crossing (2004), via [Kaggle](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset).
Book covers are loaded from [Open Library](https://openlibrary.org/dev/docs/api/covers).
