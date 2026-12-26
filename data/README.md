# Data

## Source

[Book-Crossing dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset), collected by
Cai-Nicolas Ziegler in 2004 from the Book-Crossing community:

| File | Rows | Columns |
|---|---:|---|
| `Books.csv` | 271,360 | ISBN, title, author, year, publisher, cover URLs |
| `Users.csv` | 278,858 | user id, location, age |
| `Ratings.csv` | 1,149,780 | user id, ISBN, rating (0 = implicit, 1-10 = explicit) |

> Ziegler, McNee, Konstan & Lausen (2005). *Improving Recommendation Lists Through Topic Diversification.* WWW '05.

## Layout

```
data/
├── raw/         # original CSVs (git-ignored, ~100 MB)
└── processed/   # output of the cleaning pipeline (committed, ~2 MB)
    ├── interactions.csv.gz    user_id, work_id, rating
    ├── books.csv.gz           one row per work: title, author, year, isbn, stats
    └── book_map.csv.gz        Book Galaxy: 2-D coordinates + neighbourhood per book
```

The processed files are committed, so **you only need the raw data to rebuild the pipeline from scratch**.

## Rebuilding from raw

1. Download the three CSVs from Kaggle into `data/raw/`, either manually or with the
   [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

   ```bash
   kaggle datasets download -d arashnic/book-recommendation-dataset -p data/raw --unzip
   ```

2. Run the pipeline:

   ```bash
   make data          # python -m bookcompass.data
   ```

## Cleaning steps (`src/bookcompass/data.py`)

| Problem | Fix |
|---|---|
| 3 rows with the author glued onto the title, shifting every column | detected and shifted back |
| Mojibake (`cÃ¡liz`) and HTML entities (`&amp;`) in text | re-decoded as UTF-8 / unescaped |
| Years of 0 or after 2006 | set to missing |
| Ages of 0 or 244 | set to missing (kept 5-100) |
| 118k ratings (10%) referencing ISBNs not in `Books.csv` | dropped |
| One book, many ISBNs (editions) | merged into a *work* on normalised title + author |
| Same user rated several editions | kept the highest rating |
| Half of all books / users have a single interaction | iterative k-core filter: users ≥ 5, books ≥ 10 |
