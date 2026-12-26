import numpy as np
import pandas as pd

from bookcompass import data


def raw_books(rows):
    cols = [
        "ISBN",
        "Book-Title",
        "Book-Author",
        "Year-Of-Publication",
        "Publisher",
        "Image-URL-S",
        "Image-URL-M",
        "Image-URL-L",
    ]
    return pd.DataFrame(rows, columns=cols)


def test_normalize_isbn():
    s = pd.Series(["034545104x", " 0-345-45104-X ", None])
    assert data.normalize_isbn(s).tolist() == ["034545104X", "034545104X", ""]


def test_keys_merge_editions():
    assert data.title_key("Harry Potter (Book 3)") == data.title_key("Harry Potter (Paperback)")
    assert data.author_key("J. K. Rowling") == data.author_key("J.K. Rowling") == "jkrowling"


def test_fix_text_repairs_mojibake_and_entities():
    assert data.fix_text("Harry Potter y el cÃ¡liz de fuego") == "Harry Potter y el cáliz de fuego"
    assert data.fix_text("Tom &amp; Jerry") == "Tom & Jerry"
    assert data.fix_text("plain") == "plain"


def test_repair_shifted_rows():
    books = raw_books(
        [
            ["1", 'Good Title";Real Author"', "2000", "Some Publisher", "s", "m", "l", None],
            ["2", "Normal", "Author", "1999", "Pub", "s", "m", "l"],
        ]
    )
    fixed = data.repair_shifted_rows(books)
    assert fixed.loc[0, "Book-Title"] == "Good Title"
    assert fixed.loc[0, "Book-Author"] == "Real Author"
    assert fixed.loc[0, "Year-Of-Publication"] == "2000"
    assert fixed.loc[0, "Publisher"] == "Some Publisher"
    assert fixed.loc[1].tolist() == books.loc[1].tolist()


def test_clean_books_invalid_years_and_duplicates():
    books = raw_books(
        [
            ["0001", "A", "X", "0", "P", "s", "m", "l"],
            ["0002", "B", "Y", "2030", "P", "s", "m", "l"],
            ["0003", "C", "Z", "1995", "P", "s", "m", "l"],
            ["0003", "C dup", "Z", "1995", "P", "s", "m", "l"],
        ]
    )
    out = data.clean_books(books)
    assert len(out) == 3
    assert out["year"].isna().tolist() == [True, True, False]


def test_clean_ratings_keeps_highest_rating_per_work():
    books = pd.DataFrame({"isbn": ["000000001X", "0000000028", "0000000036"], "work_key": ["w1", "w1", "w2"]})
    ratings = pd.DataFrame(
        {
            "User-ID": ["1", "1", "1", "2"],
            "ISBN": ["000000001x", "0000000028", "9999999999", "0000000036"],
            "Book-Rating": ["0", "8", "5", "0"],
        }
    )
    out = data.clean_ratings(ratings, books)
    assert len(out) == 2  # unknown ISBN dropped, two editions of w1 merged
    assert out.set_index(["user_id", "work_key"]).loc[(1, "w1"), "rating"] == 8


def test_kcore_filter_invariant():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"user_id": rng.integers(0, 50, 600), "work_key": rng.integers(0, 80, 600)})
    out = data.kcore_filter(df, min_user=5, min_item=4)
    assert (out["user_id"].value_counts() >= 5).all()
    assert (out["work_key"].value_counts() >= 4).all()


def test_build_dataset_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    isbns = [f"{i:010d}" for i in range(4)]
    raw_books(
        [[isbn, f"Title {i}", "Author", "2000", "Pub", "s", "m", "l"] for i, isbn in enumerate(isbns)]
    ).to_csv(raw / "Books.csv", index=False)
    pd.DataFrame({"User-ID": range(1, 4), "Location": "a, b, usa", "Age": [20, 300, None]}).to_csv(
        raw / "Users.csv", index=False
    )
    ratings = [(u, isbn, (u + i) % 11) for u in range(1, 4) for i, isbn in enumerate(isbns)]
    ratings.append((9, "9999999999", 5))  # unknown book
    pd.DataFrame(ratings, columns=["User-ID", "ISBN", "Book-Rating"]).to_csv(raw / "Ratings.csv", index=False)

    interactions, books = data.build_dataset(raw, tmp_path / "out", min_user=2, min_item=2)
    assert len(interactions) == 12
    assert sorted(books["work_id"]) == [0, 1, 2, 3]
    loaded_inter, loaded_books = data.load_processed(tmp_path / "out")
    pd.testing.assert_frame_equal(loaded_inter, interactions)
    X, user_ids = data.to_csr(loaded_inter, len(loaded_books))
    assert X.shape == (3, 4) and X.nnz == 12 and set(X.data) == {1.0}


def test_clean_users():
    users = pd.DataFrame(
        {
            "User-ID": ["1", "2", "3"],
            "Location": ["nyc, new york, usa", "x, y, ", ""],
            "Age": ["30", "244", None],
        }
    )
    out = data.clean_users(users)
    assert out["country"].tolist()[0] == "usa"
    assert out["country"].isna().tolist()[1:] == [True, True]
    assert out["age"].tolist()[0] == 30 and out["age"].isna().tolist()[1:] == [True, True]
