"""Reproducible model comparison: tune on a validation split, report on test.

Protocol
--------
1. Hold out 20% of every user's interactions as the **test** set.
2. Split the remaining data again (20% per user) into train / **validation**.
3. Grid-search each model's hyperparameters on validation NDCG@10.
4. Refit the best configuration on the full training data and evaluate once
   on the untouched test set.

Run with ``python -m bookcompass.experiments`` (a few minutes).
Writes ``reports/tuning.csv``, ``reports/results.csv``, ``reports/best_params.json``,
``reports/RESULTS.md`` and figures in ``reports/figures/``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bookcompass import config
from bookcompass.data import load_processed, to_csr
from bookcompass.evaluation import evaluate, train_test_split_per_user
from bookcompass.models import MODELS

log = logging.getLogger(__name__)

PARAM_GRID: dict[str, dict[str, list]] = {
    "Popularity": {},
    "ItemKNN": {"k": [5, 10, 25, 50, 100], "shrink": [0, 10]},
    "UserKNN": {"k": [25, 50, 100, 200, 400], "shrink": [0, 10]},
    "SVD": {"n_factors": [32, 64, 128, 256]},
}
TUNE_METRIC = "ndcg@10"
ACTIVITY_BINS = [0, 10, 20, 50, np.inf]
ACTIVITY_LABELS = ["<10", "10-19", "20-49", "50+"]


def grid(params: dict[str, list]) -> list[dict]:
    keys = list(params)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*params.values())]


def run(
    reports_dir: Path = config.REPORTS_DIR, k: int = config.TOP_K, models: list[str] | None = None
) -> pd.DataFrame:
    interactions, books = load_processed()
    X, _ = to_csr(interactions, len(books))
    train, test = train_test_split_per_user(X, config.TEST_FRACTION, config.RANDOM_SEED)
    train_sub, valid = train_test_split_per_user(train, config.TEST_FRACTION, config.RANDOM_SEED + 1)
    log.info(
        "Users %d | books %d | train %d | valid %d | test %d",
        X.shape[0],
        X.shape[1],
        train_sub.nnz,
        valid.nnz,
        test.nnz,
    )

    tuning_rows, results, best_params, per_user_all = [], [], {}, {}
    for name in models or list(PARAM_GRID):
        cls = MODELS[name]
        # --- 1. tune on validation -----------------------------------------
        best_score, best = -1.0, {}
        for params in grid(PARAM_GRID[name]):
            t0 = time.perf_counter()
            model = cls(**params).fit(train_sub)
            metrics, _ = evaluate(model, train_sub, valid, k=k)
            tuning_rows.append(
                {"model": name, "params": json.dumps(params), **metrics, "seconds": time.perf_counter() - t0}
            )
            log.info("  %-12s %-50s valid %s=%.4f", name, params, TUNE_METRIC, metrics[TUNE_METRIC])
            if metrics[TUNE_METRIC] > best_score:
                best_score, best = metrics[TUNE_METRIC], params
        best_params[name] = best

        # --- 2. refit on full train, evaluate on test -----------------------
        t0 = time.perf_counter()
        model = cls(**best).fit(train)
        fit_seconds = time.perf_counter() - t0
        metrics, per_user = evaluate(model, train, test, k=k)
        results.append({"model": name, "params": json.dumps(best), **metrics, "fit_seconds": fit_seconds})
        per_user_all[name] = per_user
        log.info(
            "%-12s TEST ndcg@%d=%.4f recall@%d=%.4f", name, k, metrics[f"ndcg@{k}"], k, metrics[f"recall@{k}"]
        )

    reports_dir = Path(reports_dir)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results)
    pd.DataFrame(tuning_rows).to_csv(reports_dir / "tuning.csv", index=False, float_format="%.5f")
    results_df.to_csv(reports_dir / "results.csv", index=False, float_format="%.5f")
    (reports_dir / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n", encoding="utf-8")

    activity = _metrics_by_activity(per_user_all, train, k)
    activity.to_csv(reports_dir / "results_by_activity.csv", index=False, float_format="%.5f")
    _write_markdown(results_df, activity, reports_dir / "RESULTS.md", k, X, train, valid, test)
    _plot(results_df, activity, reports_dir / "figures", k)
    return results_df


def _metrics_by_activity(per_user: dict[str, pd.DataFrame], train, k: int) -> pd.DataFrame:
    """NDCG@k split by how many books the user has in the training set."""
    n_train = np.diff(train.indptr)
    rows = []
    for name, df in per_user.items():
        bucket = pd.cut(n_train[df["user"]], bins=ACTIVITY_BINS, right=False, labels=ACTIVITY_LABELS)
        grouped = df.groupby(bucket, observed=True)[f"ndcg@{k}"].agg(["mean", "size"])
        for b, row in grouped.iterrows():
            rows.append(
                {"model": name, "train_books": b, f"ndcg@{k}": row["mean"], "users": int(row["size"])}
            )
    return pd.DataFrame(rows)


def _write_markdown(
    results: pd.DataFrame, activity: pd.DataFrame, path: Path, k: int, X, train, valid, test
) -> None:
    cols = [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hit_rate@{k}"]
    lines = [
        "# Offline evaluation results",
        "",
        "_Auto-generated by `python -m bookcompass.experiments`. Do not edit by hand._",
        "",
        f"* Users: **{X.shape[0]:,}** | Books: **{X.shape[1]:,}** | Interactions: **{X.nnz:,}** "
        f"| Density: **{X.nnz / (X.shape[0] * X.shape[1]):.3%}**",
        f"* Split: train {train.nnz:,} / test {test.nnz:,} (20% per user, seed {config.RANDOM_SEED}); "
        f"hyperparameters tuned on a further validation split ({valid.nnz:,} interactions) by NDCG@{k}.",
        "* ± values are 95% confidence half-widths over users.",
        "",
        "## Test-set metrics",
        "",
        "| Model | "
        + " | ".join(c.replace("_", " ").title() for c in cols)
        + " | Coverage | Novelty | Fit (s) | Best params |",
        "|---|" + "---:|" * (len(cols) + 3) + "---|",
    ]
    best = results.loc[results[f"ndcg@{k}"].idxmax(), "model"]
    for _, r in results.sort_values(f"ndcg@{k}", ascending=False).iterrows():
        cells = [f"{r[c]:.4f} ± {r[c + '_ci95']:.4f}" for c in cols]
        name = f"**{r['model']}**" if r["model"] == best else r["model"]
        params = ", ".join(f"{a}={b}" for a, b in json.loads(r["params"]).items()) or "–"
        lines.append(
            f"| {name} | "
            + " | ".join(cells)
            + f" | {r['coverage']:.1%} | {r['novelty']:.2f} | {r['fit_seconds']:.1f} | {params} |"
        )
    pivot = activity.pivot(index="model", columns="train_books", values=f"ndcg@{k}")[ACTIVITY_LABELS]
    users = activity.drop_duplicates("train_books").set_index("train_books")["users"]
    lines += [
        "",
        f"## NDCG@{k} by user activity (books in training set)",
        "",
        "| Model | " + " | ".join(f"{c} ({users[c]:,} users)" for c in pivot.columns) + " |",
        "|---|" + "---:|" * len(pivot.columns),
    ]
    for name, row in pivot.loc[results["model"]].iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(results: pd.DataFrame, activity: pd.DataFrame, fig_dir: Path, k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = results.sort_values(f"ndcg@{k}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric in zip(axes, [f"ndcg@{k}", f"recall@{k}"], strict=True):
        colors = ["#2a6f97" if m == order["model"].iloc[-1] else "#a9c4d6" for m in order["model"]]
        ax.barh(order["model"], order[metric], xerr=order[f"{metric}_ci95"], color=colors, capsize=3)
        ax.set_xlabel(metric.upper().replace("@", " @ "))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Test-set ranking quality (higher is better, bars = 95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    pivot = activity.pivot(index="train_books", columns="model", values=f"ndcg@{k}").loc[ACTIVITY_LABELS]
    pivot = pivot[results.sort_values(f"ndcg@{k}", ascending=False)["model"]]
    pivot.plot(ax=ax, marker="o")
    ax.set_xlabel("Books the user has in the training set")
    ax.set_ylabel(f"NDCG@{k}")
    ax.set_title("Accuracy grows with user history", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "ndcg_by_activity.png", dpi=150)
    plt.close(fig)


def serendipity_tradeoff(
    reports_dir: Path = config.REPORTS_DIR,
    models: tuple[str, ...] = ("ItemKNN", "UserKNN", "SVD"),
    levels: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8),
    k: int = config.TOP_K,
) -> pd.DataFrame:
    """How much accuracy does the app's "adventurousness" slider cost?

    Evaluates :class:`~bookcompass.rerank.NoveltyReranked` on the test split at
    several adventurousness levels and reports accuracy next to novelty,
    coverage and the median popularity percentile of what gets recommended.
    """
    from bookcompass.recommender import load_best_params
    from bookcompass.rerank import NoveltyReranked, log_popularity

    interactions, books = load_processed()
    X, _ = to_csr(interactions, len(books))
    train, test = train_test_split_per_user(X, config.TEST_FRACTION, config.RANDOM_SEED)
    params = load_best_params(reports_dir / "best_params.json")
    pop_pct = pd.Series(np.asarray(train.sum(axis=0)).ravel()).rank(pct=True).to_numpy() * 100

    rows = []
    for name in models:
        base = MODELS[name](**params[name]).fit(train)
        for a in levels:
            model = NoveltyReranked(base, adventurousness=a)
            model.popularity_ = log_popularity(train)  # base already fitted: set popularity only
            metrics, _ = evaluate(model, train, test, k=k)
            sample = np.arange(0, train.shape[0], 7)  # popularity of what users actually see
            recs = model.recommend(train[sample], k=k)
            rows.append(
                {
                    "model": name,
                    "adventurousness": a,
                    **metrics,
                    "median_popularity_pct": float(np.median(pop_pct[recs])),
                }
            )
            log.info(
                "%-12s a=%.1f ndcg@%d=%.4f novelty=%.2f coverage=%.1f%%",
                name,
                a,
                k,
                metrics[f"ndcg@{k}"],
                metrics["novelty"],
                100 * metrics["coverage"],
            )
    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / "tradeoff.csv", index=False, float_format="%.5f")
    _plot_tradeoff(df, reports_dir / "figures" / "serendipity_tradeoff.png", k)
    return df


def _plot_tradeoff(df: pd.DataFrame, path: Path, k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (name, g), color in zip(
        df.groupby("model", sort=False), ["#2a6f97", "#81b29a", "#e07a5f"], strict=False
    ):
        base = g[f"ndcg@{k}"].iloc[0]
        axes[0].plot(g["median_popularity_pct"], g[f"ndcg@{k}"] / base * 100, "o-", color=color, label=name)
        for _, r in g.iterrows():
            if name == "ItemKNN" and r["adventurousness"] in (0.0, 0.3, 0.6):
                axes[0].annotate(
                    f"a={r['adventurousness']:.1f}",
                    (r["median_popularity_pct"], r[f"ndcg@{k}"] / base * 100),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7,
                    color=color,
                )
        axes[1].plot(g["adventurousness"], g["coverage"] * 100, "o-", color=color, label=name)
    axes[0].invert_xaxis()
    axes[0].set_xlabel("median popularity percentile of recommendations (← mainstream · niche →)")
    axes[0].set_ylabel(f"NDCG@{k}, % of a=0")
    axes[0].set_title("Accuracy kept vs. how niche the picks get", fontsize=11)
    axes[1].set_xlabel("adventurousness a")
    axes[1].set_ylabel("catalog coverage (%)")
    axes[1].set_title("Share of the catalogue that gets recommended", fontsize=11)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="*", choices=list(PARAM_GRID), help="subset of models to run")
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument(
        "--tradeoff",
        action="store_true",
        help="only run the adventurousness (novelty re-ranking) trade-off study",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    if args.tradeoff:
        df = serendipity_tradeoff(args.reports_dir)
        print(
            df[
                [
                    "model",
                    "adventurousness",
                    "ndcg@10",
                    "recall@10",
                    "coverage",
                    "novelty",
                    "median_popularity_pct",
                ]
            ].to_string(index=False, float_format="%.4f")
        )
        return
    results = run(args.reports_dir, models=args.models)
    cols = ["model", "precision@10", "recall@10", "ndcg@10", "hit_rate@10", "coverage", "novelty"]
    print(results[cols].sort_values("ndcg@10", ascending=False).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
