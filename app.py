"""BookCompass: a book-discovery app built on collaborative filtering.

Run with ``streamlit run app.py``. The app reads the processed data committed
in ``data/processed/``, so no raw-data download is needed.
"""

from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from bookcompass import config
from bookcompass.recommender import YEAR_MAX, YEAR_MIN, BookFilter, BookRecommender

st.set_page_config(page_title="BookCompass", page_icon="🧭", layout="wide")

MODEL_INFO = {
    "ItemKNN": "“Readers who liked X also liked Y.” Most accurate in offline tests.",
    "UserKNN": "“Readers like you also read Y.” Finds the 200 most similar readers.",
    "SVD": "Matrix factorisation: finds broader patterns in reading taste.",
}
GRID_COLS = 5

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
.hero h1 {font-size: 2.3rem; margin-bottom: 0;}
.hero p {opacity: .75; margin-top: .2rem;}
.book-card {display:flex; flex-direction:column; gap:.25rem; margin-bottom:.3rem;}
.book-cover {aspect-ratio:2/3; border-radius:6px; background-size:cover; background-position:center;
  box-shadow:0 2px 8px rgba(0,0,0,.18); display:flex; align-items:flex-end; overflow:hidden;}
.book-cover span {font-size:.72rem; color:#fff; padding:.45rem; line-height:1.2;
  background:linear-gradient(transparent, rgba(0,0,0,.6)); width:100%;}
.book-title {font-weight:600; font-size:.86rem; line-height:1.25; height:2.5em;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;}
.book-meta {font-size:.75rem; opacity:.72; line-height:1.3; height:2.6em; overflow:hidden;}
.book-why {font-size:.72rem; opacity:.68; font-style:italic; line-height:1.25; height:2.5em; overflow:hidden;}
.pill {display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.75rem;
  background:rgba(42,111,151,.12); color:#2a6f97; margin:.1rem .25rem .1rem 0;}
.mini {font-size:.78rem; line-height:1.25; margin-top:.25rem;}
.cover-sm {height:150px; aspect-ratio:auto;}
.cover-md {max-width:210px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data and models (loaded once per server)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading 477k reading interactions…")
def get_recommender() -> BookRecommender:
    return BookRecommender.from_processed()


@st.cache_data(show_spinner=False)
def tradeoff_table() -> pd.DataFrame | None:
    path = config.REPORTS_DIR / "tradeoff.csv"
    return pd.read_csv(path) if path.exists() else None


def ensure_model(name: str) -> None:
    """Train a model the first time it is needed, with a spinner."""
    if name not in rec._models:
        with st.spinner(f"Training {name} on {rec.X.nnz:,} interactions (first time only)…"):
            rec.model(name)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def cover_style(isbn: str, image_url: str, work_id: int) -> str:
    """Layered CSS backgrounds: Open Library cover, then the dataset's Amazon
    cover, then a coloured placeholder. Images that fail to load are skipped."""
    hue = (int(work_id) * 47) % 360
    layers = [f"url('https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false')"]
    if isinstance(image_url, str) and image_url.startswith("http"):
        layers.append(f"url('{html.escape(image_url)}')")
    layers.append(f"linear-gradient(160deg, hsl({hue},45%,42%), hsl({(hue + 40) % 360},50%,25%))")
    return "background-image:" + ", ".join(layers) + ";"


def card_html(b: pd.Series, why: str = "") -> str:
    title = html.escape(b["title"])
    year = "" if pd.isna(b["year"]) else f" · {int(b['year'])}"
    rating = "" if pd.isna(b["avg_rating"]) else f"★ {b['avg_rating']:.1f} · {b['n_interactions']:,} readers"
    return (
        f'<div class="book-card">'
        f'<div class="book-cover" style="{cover_style(b["isbn"], b["image_url"], b["work_id"])}">'
        f"<span>{html.escape(short(b['title'], 60))}</span></div>"
        f'<div class="book-title" title="{title}">{title}</div>'
        f'<div class="book-meta">{html.escape(b["author"])}{year}<br>{rating}</div>'
        + (f'<div class="book-why">{why}</div>' if why else "")
        + "</div>"
    )


def book_grid(df: pd.DataFrame, key: str, why=None) -> None:
    """Cards in rows of five, each with a Details button that opens the book dialog."""
    if df.empty:
        st.info("No books match your filters here. Try loosening them.")
        return
    for start in range(0, len(df), GRID_COLS):
        cols = st.columns(GRID_COLS)
        for col, (_, b) in zip(cols, df.iloc[start : start + GRID_COLS].iterrows(), strict=False):
            with col:
                st.markdown(card_html(b, why(b) if why else ""), unsafe_allow_html=True)
                if st.button("Details", key=f"{key}-{b['work_id']}", width="stretch"):
                    book_dialog(int(b["work_id"]))


def short(text: str, n: int = 45) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def describe(b: pd.Series, also_read: list[str]) -> str:
    """A short description built only from the data."""
    text = f"*{b['title']}* by {b['author']}"
    facts = []
    if not pd.isna(b["year"]):
        facts.append(f"earliest edition in our data from {int(b['year'])}")
    if b["publisher"] != "Unknown":
        facts.append(f"this edition by {b['publisher']}")
    text += (", " + ", ".join(facts) + ".") if facts else "."
    if not pd.isna(b["avg_rating"]):
        text += (
            f" Rated **{b['avg_rating']:.1f}/10** by {b['n_ratings']:,} readers "
            f"({b['n_interactions']:,} picked it up in total)."
        )
    if also_read:
        titles = [f"*{t}*" for t in also_read[:3]]
        joined = titles[0] if len(titles) == 1 else ", ".join(titles[:-1]) + " and " + titles[-1]
        text += f" Readers who loved it also read {joined}."
    return text


@st.dialog("📖 Book details", width="large")
def book_dialog(work_id: int) -> None:
    b = rec.books.loc[work_id]
    also = rec.similar_books(work_id, 5, "ItemKNN")
    left, right = st.columns([1, 3])
    with left:
        st.markdown(
            f'<div class="book-cover cover-md" style="{cover_style(b["isbn"], b["image_url"], work_id)}">'
            f"<span>{html.escape(short(b['title'], 60))}</span></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(f"### {html.escape(b['title'])}")
        pills = []
        if not pd.isna(b["avg_rating"]):
            pills.append(f"★ {b['avg_rating']:.1f}/10 from {b['n_ratings']:,} ratings")
        pills.append(f"top {max(100 - rec.popularity_pct[work_id], 1):.0f}% most-read")
        if b["n_editions"] > 1:
            pills.append(f"{b['n_editions']} editions merged")
        if rec.galaxy is not None:
            pills.append(f"🎭 {rec.genre_of(work_id)}")
        st.markdown(
            "".join(f'<span class="pill">{html.escape(p)}</span>' for p in pills), unsafe_allow_html=True
        )
        st.markdown(describe(b, also["title"].tolist()))

        on_shelf = work_id in st.session_state["shelf"]
        if st.button(
            "✓ On your shelf" if on_shelf else "＋ Add to my shelf", disabled=on_shelf, type="primary"
        ):
            st.session_state["pending_shelf_add"] = work_id
            st.rerun()

    st.markdown("**Readers who loved it also read**")
    for col, (_, s) in zip(st.columns(5), also.iterrows(), strict=False):
        style = cover_style(s["isbn"], s["image_url"], s["work_id"])
        col.markdown(
            f'<div class="book-cover cover-sm" style="{style}">'
            f"<span>{html.escape(short(s['title'], 50))}</span></div>"
            f'<div class="mini"><b>{html.escape(short(s["title"], 40))}</b><br>'
            f"{s['co_readers']} shared readers</div>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
rec = get_recommender()
labels = {int(w): rec.label(int(w)) for w in rec.books["work_id"]}
ids = list(labels)


def first_match(query: str) -> int:
    return int(rec.search(query).work_id[0])


if "shelf" not in st.session_state:
    st.session_state["shelf"] = [first_match(q) for q in ("fellowship of the ring", "dune", "ender's game")]
# A book added from the details dialog is applied here, before the shelf widget is drawn.
if (pending := st.session_state.pop("pending_shelf_add", None)) is not None:
    if pending not in st.session_state["shelf"]:
        st.session_state["shelf"] = [*st.session_state["shelf"], pending]

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
head, settings = st.columns([5, 1], vertical_alignment="bottom")
with head:
    st.markdown(
        '<div class="hero"><h1>🧭 BookCompass</h1>'
        f"<p>Book discovery learned from {rec.X.nnz:,} reading interactions by {rec.X.shape[0]:,} readers"
        " in the Book-Crossing community.</p></div>",
        unsafe_allow_html=True,
    )
with settings, st.popover("⚙️ Settings", width="stretch"):
    model_name = st.radio("Recommendation model", list(MODEL_INFO), index=0)
    st.caption(MODEL_INFO[model_name])
    n_recs = st.slider("Books per list", 5, 20, 10, step=5)

# ---- Filters (apply to every list in the app) -------------------------------
POPULARITY_LABELS = {
    "any": "Any",
    "bestsellers": "🔥 Bestsellers (top 10%)",
    "hidden_gems": "💎 Hidden gems (less-read half)",
}
FILTER_KEYS = ("f_genres", "f_years", "f_rating", "f_pop")


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


with st.container(border=True):
    f1, f2, f3, f4 = st.columns([2.3, 1.7, 1.2, 1.6])
    genres = f1.multiselect(
        "🎭 Genre",
        rec.genres(),
        key="f_genres",
        placeholder="All genres",
        help="The 16 Book Galaxy groups, found from reading behaviour alone and labelled afterwards.",
    )
    years = f2.slider(
        "📅 Published",
        YEAR_MIN,
        YEAR_MAX,
        (YEAR_MIN, YEAR_MAX),
        key="f_years",
        help="Year of the earliest edition in the data. 1900 = 1900 or earlier.",
    )
    min_rating = f3.slider(
        "⭐ Min. rating", 0.0, 9.5, 0.0, step=0.5, key="f_rating", help="Average crowd rating /10. 0 = off."
    )
    popularity = f4.selectbox(
        "📈 Popularity", list(POPULARITY_LABELS), key="f_pop", format_func=POPULARITY_LABELS.get
    )

book_filter = BookFilter(genres=genres, years=tuple(years), min_rating=min_rating, popularity=popularity)
allowed = book_filter.mask(rec) if book_filter.active else None
if allowed is not None:
    msg, reset = st.columns([5, 1], vertical_alignment="center")
    msg.caption(
        f"Filters on: every list below only shows the {allowed.sum():,} of {len(rec.books):,} matching books."
    )
    reset.button("✕ Reset filters", on_click=reset_filters, type="tertiary")

tabs = st.tabs(
    ["🔍 Discover", "✨ My Shelf", "👥 Book Club", "🌌 Book Galaxy", "🏆 Top Rated", "📊 How it works"]
)

# ---- Discover ---------------------------------------------------------------
with tabs[0]:
    work_id = st.selectbox(
        "Find a book you enjoyed (type a title or author)",
        options=ids,
        index=ids.index(first_match("harry potter azkaban")),
        format_func=labels.get,
    )
    ensure_model(model_name)
    left, right = st.columns([1, 5])
    with left:
        st.markdown(card_html(rec.books.loc[work_id]), unsafe_allow_html=True)
        if st.button("Details", key="discover-main", width="stretch"):
            book_dialog(int(work_id))
    with right:
        st.subheader("Readers of this book also read")
        similar = rec.similar_books(work_id, n_recs, model_name, allowed=allowed)
        if allowed is not None and 0 < len(similar) < n_recs:
            st.caption(f"Only {len(similar)} of this book's close neighbours match your filters.")
        book_grid(similar, "similar", why=lambda r: f"{r['co_readers']:,} shared readers")

# ---- My Shelf ---------------------------------------------------------------
with tabs[1]:
    st.multiselect("Your shelf: books you love", options=ids, key="shelf", format_func=labels.get)
    shelf = st.session_state["shelf"]
    if not shelf:
        st.info("Add a few books (or use **＋ Add to my shelf** on any book's details) to get started.")
    else:
        adv = st.slider(
            "🎲 Adventurousness: comfort zone ← → hidden gems",
            0.0,
            0.8,
            0.2,
            step=0.1,
            help="Re-ranks recommendations to favour less-read books. 0 = pure relevance.",
        )
        trade = tradeoff_table()
        if trade is not None:
            measured = trade[trade["model"] == model_name]
            row = measured[measured["adventurousness"].round(1) == round(adv, 1)]
            if not row.empty:
                base, r = measured.iloc[0], row.iloc[0]
                st.caption(
                    f"Measured offline at this setting: keeps {r['recall@10'] / base['recall@10']:.0%} of "
                    f"recall while the typical pick drops from the {base['median_popularity_pct']:.0f}th to "
                    f"the {r['median_popularity_pct']:.0f}th popularity percentile."
                )
        ensure_model(model_name)
        recs = rec.recommend_for_books(shelf, n_recs, model_name, adventurousness=adv, allowed=allowed)
        st.subheader(f"Recommended for you · {model_name}")
        book_grid(
            recs, "shelf", why=lambda r: "because you liked " + html.escape(short(r["because_you_liked"]))
        )

        st.divider()
        st.subheader("🧬 Your Reading DNA")
        dna = rec.reading_dna(shelf)
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Mainstream-o-meter",
            f"{dna['mainstream_score']:.0f}/100",
            help="Average popularity percentile of your books. 100 = only bestsellers.",
        )
        c2.metric(
            "Your era",
            dna["median_year"] or "–",
            help="Median year (earliest edition in the data) of your shelf.",
        )
        c3.metric("Crowd rating of your picks", f"{dna['avg_rating']:.1f}/10" if dna["avg_rating"] else "–")
        if dna["neighbourhoods"]:
            st.markdown("**Your genres** (Book Galaxy groups)")
            for name, share in dna["neighbourhoods"].items():
                st.progress(share, text=f"🎭 {name} · {share:.0%}")

# ---- Book Club --------------------------------------------------------------
with tabs[2]:
    st.markdown(
        "Choosing one book for several people is a different problem from recommending to one: "
        "the pick has to work for **everyone**. Add each member's favourites."
    )
    n_members = st.segmented_control("Members", [2, 3, 4], default=2) or 2
    starters = [
        ["da vinci code", "the firm grisham"],
        ["bridget jones's diary", "shopaholic"],
        ["harry potter sorcerer", "golden compass"],
        ["the hobbit", "dune"],
    ]
    members, names = [], []
    for i, col in enumerate(st.columns(n_members)):
        with col:
            name = st.text_input("Name", value=["Alex", "Sam", "Riya", "Jo"][i], key=f"club-name-{i}")
            picks = st.multiselect(
                "Favourites",
                ids,
                key=f"club-books-{i}",
                format_func=labels.get,
                default=[first_match(q) for q in starters[i]],
            )
            names.append(name or f"Member {i + 1}")
            members.append(picks)
    strategy = st.radio(
        "Strategy",
        ["least_misery", "average"],
        horizontal=True,
        format_func={
            "least_misery": "😌 Nobody's unhappy (least misery)",
            "average": "😀 Most total happiness (average)",
        }.get,
    )
    if sum(map(bool, members)) < 2:
        st.info("Give at least two members some favourites.")
    else:
        ensure_model("SVD")
        club = rec.recommend_for_group(members, n_recs, "SVD", strategy, allowed=allowed)
        active = [n for n, m in zip(names, members, strict=True) if m]
        st.subheader("Your next book-club read")
        st.caption(
            "Uses the SVD model, whose latent factors capture broad taste, which helps find common ground "
            "between different readers. Widely disliked books are excluded."
        )
        book_grid(
            club,
            "club",
            why=lambda r: " · ".join(
                f"top {r[f'top_pct_{i}']:g}% for {html.escape(n)}" for i, n in enumerate(active)
            ),
        )

# ---- Book Galaxy -------------------------------------------------------------
with tabs[3]:
    if rec.galaxy is None:
        st.info("Run `python -m bookcompass.galaxy` to build the map.")
    else:
        st.markdown(
            "Every dot is a book, placed by **who reads it**: books with overlapping readers end up close "
            "together. The model never saw a genre label, yet genre-like groups appear on their own. "
            "We labelled each group afterwards by reading its most-read titles (a few groups are mixed). "
            "Your shelf is shown as black diamonds, and the filters above also apply to the map."
        )
        g = rec.galaxy.merge(rec.books[["work_id", "title", "author", "n_interactions"]], on="work_id")
        shelf = st.session_state["shelf"]
        on_shelf = g["work_id"].isin(shelf).to_numpy()
        if allowed is not None:
            shown = g[allowed | on_shelf]
        else:
            shown = g[(g["work_id"] < 5000).to_numpy() | on_shelf]  # the 5,000 most-read books + your shelf
        centroids = g[g["genre"].isin(shown["genre"])].groupby("genre")[["x", "y"]].median().reset_index()
        dots = (
            alt.Chart(shown)
            .mark_circle(opacity=0.55)
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                color=alt.Color(
                    "genre:N",
                    scale=alt.Scale(scheme="tableau20", domain=rec.genres()),
                    legend=alt.Legend(title="Genre", orient="right", labelLimit=240),
                ),
                size=alt.Size("n_interactions:Q", scale=alt.Scale(range=[8, 160]), legend=None),
                tooltip=[
                    "title",
                    "author",
                    alt.Tooltip("n_interactions:Q", title="readers"),
                    "genre",
                    alt.Tooltip("cluster_name:N", title="top authors here"),
                ],
            )
        )
        stars = (
            alt.Chart(g[g["work_id"].isin(shelf)])
            .mark_point(shape="diamond", size=260, filled=True, color="#111", stroke="white", strokeWidth=1.5)
            .encode(x="x:Q", y="y:Q", tooltip=["title", "author"])
        )
        cluster_labels = (
            alt.Chart(centroids)
            .mark_text(fontSize=11, fontWeight="bold", opacity=0.75)
            .encode(x="x:Q", y="y:Q", text="genre:N")
        )
        st.altair_chart((dots + cluster_labels + stars).properties(height=640).interactive(), width="stretch")

        hood = st.selectbox("Explore a genre", rec.genres())
        in_hood = (g["genre"] == hood).to_numpy()
        if allowed is not None:
            in_hood = in_hood & allowed  # a new array: pandas may hand back a read-only view
        top = g[in_hood].nsmallest(n_recs, "work_id")["work_id"]
        book_grid(rec.books.loc[top], "galaxy")

# ---- Top Rated --------------------------------------------------------------
with tabs[4]:
    c1, c2 = st.columns(2)
    min_ratings = c1.slider("Minimum explicit ratings", 5, 200, 30, step=5)
    prior = c2.slider(
        "Prior weight m (Bayesian shrinkage)",
        0,
        200,
        50,
        step=10,
        help="How many 'average' ratings each book starts with. 0 = raw mean.",
    )
    st.subheader("Highest rated (Bayesian average)")
    st.caption(
        f"score = (v·R + m·C) / (v + m), where C = {rec.global_mean_rating:.2f} is the mean rating across "
        "all books. Stops books with a handful of 10/10 ratings topping the list."
    )
    top_books = rec.top_rated(n_recs, min_ratings, prior, allowed=allowed)
    if top_books.empty and allowed is not None:
        st.caption("Tip: lower **Minimum explicit ratings**. Less-read books rarely have many ratings.")
    book_grid(top_books, "top", why=lambda r: f"weighted score {r['bayesian_rating']:.2f}")
    st.subheader("Most read")
    st.caption(
        "Popular is not the same as good: the most-read book, *Wild Animus*, was given away free as a "
        "promotion and has one of the lowest average ratings in the dataset."
    )
    book_grid(rec.most_read(n_recs, allowed), "mostread")

# ---- How it works -------------------------------------------------------------
with tabs[5]:
    st.markdown(
        """
**Pipeline.** 1.15M raw ratings → fix malformed rows and text encoding → merge editions of the same book
into one *work* (271k ISBNs → 235k works) → drop ratings of unknown books → keep readers with ≥ 5 books
and books with ≥ 10 readers → 477k interactions.

**Task.** Recommend 10 books per reader from implicit feedback (62% of interactions have no score, so any
interaction counts as interest). 20% of each reader's books are hidden as a test set, and hyperparameters
are tuned on a separate validation split.
"""
    )
    results_path = config.REPORTS_DIR / "results.csv"
    if results_path.exists():
        res = pd.read_csv(results_path).sort_values("ndcg@10", ascending=False)
        table = res[["model", "precision@10", "recall@10", "ndcg@10", "hit_rate@10", "coverage"]].assign(
            params=res["params"].map(lambda p: ", ".join(f"{k}={v}" for k, v in json.loads(p).items()) or "–")
        )
        st.dataframe(
            table.style.format({c: "{:.4f}" for c in table.columns[1:5]} | {"coverage": "{:.1%}"}),
            hide_index=True,
            width="stretch",
        )
    for fig in ("model_comparison.png", "serendipity_tradeoff.png", "ndcg_by_activity.png"):
        path = config.FIGURES_DIR / fig
        if path.exists():
            st.image(str(path))
