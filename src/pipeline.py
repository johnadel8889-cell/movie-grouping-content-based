"""Clean TMDB metadata, tune every clustering model with GridSearchCV, and save results."""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import AgglomerativeClustering, BisectingKMeans, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestCentroid
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize


def parse_list(value) -> list[str]:
    """Parse TMDB JSON-like list fields safely, returning readable names."""
    if pd.isna(value) or not str(value).strip():
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return re.findall(r"['\"]name['\"]\s*:\s*['\"]([^'\"]+)", str(value))
    if isinstance(parsed, list):
        return [str(item.get("name", "")).strip() for item in parsed if isinstance(item, dict) and item.get("name")]
    return []


def load_keywords(path: Path) -> pd.DataFrame:
    """Read the optional TMDB keywords.csv (columns: id, keywords)."""
    kw = pd.read_csv(path, low_memory=False)
    kw["id"] = pd.to_numeric(kw["id"], errors="coerce")
    return kw.dropna(subset=["id"]).drop_duplicates("id")[["id", "keywords"]]


def load_credits(path: Path) -> pd.DataFrame:
    """Read TMDB cast and crew fields from credits.csv."""
    credits = pd.read_csv(path, low_memory=False)
    credits["id"] = pd.to_numeric(credits["id"], errors="coerce")
    return credits.dropna(subset=["id"]).drop_duplicates("id")[["id", "cast", "crew"]]


def parse_credit_items(value) -> list[dict]:
    if pd.isna(value) or not str(value).strip():
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def parse_credits(cast_value, crew_value) -> tuple[list[str], list[str]]:
    cast = [str(item.get("name", "")).strip() for item in parse_credit_items(cast_value) if item.get("name")][:5]
    directors = [str(item.get("name", "")).strip() for item in parse_credit_items(crew_value)
                 if str(item.get("job", "")).strip().lower() == "director" and item.get("name")]
    return cast, directors


def clean_movies(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"title", "overview", "genres"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df = raw.copy()
    initial_rows = len(df)
    dedupe_keys = [c for c in ("id", "title") if c in df.columns]
    df = df.drop_duplicates(subset=dedupe_keys)
    duplicates_removed = initial_rows - len(df)
    missing_overview = int(df["overview"].isna().sum())
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["overview"] = df["overview"].fillna("").astype(str).str.strip()
    df["genres_list"] = df["genres"].map(parse_list)
    keywords_used = "keywords" in df.columns
    if keywords_used:
        df["keywords_list"] = df["keywords"].map(parse_list)
    else:
        df["keywords_list"] = [[] for _ in range(len(df))]
    credits_used = "cast" in df.columns and "crew" in df.columns
    if not credits_used:
        raise ValueError("cast and crew data are required. Add credits.csv beside movies_metadata.csv.")
    parsed_credits = [parse_credits(cast, crew) for cast, crew in zip(df["cast"], df["crew"])]
    df["cast_names"] = [item[0] for item in parsed_credits]
    df["director_names"] = [item[1] for item in parsed_credits]
    keyword_text = df["keywords_list"].map(lambda values: " ".join(values))
    cast_text = df["cast_names"].map(lambda values: " ".join(name.replace(" ", "_") for name in values))
    director_text = df["director_names"].map(lambda values: " ".join(name.replace(" ", "_") for name in values))
    df["content"] = (df["overview"] + " " + keyword_text + " " + cast_text + " " + director_text).str.replace(r"\s+", " ", regex=True).str.strip()
    # Keep only usable content records with real cast and director metadata.
    no_genres = int(df["genres_list"].map(len).eq(0).sum())
    has_title_and_genre = (df["title"] != "") & df["genres_list"].map(bool)
    has_people = df["cast_names"].map(bool) & df["director_names"].map(bool)
    removed_without_genres_or_title = int((~has_title_and_genre).sum())
    removed_without_cast_or_director = int((has_title_and_genre & ~has_people).sum())
    df = df[has_title_and_genre & has_people].copy()
    if "release_date" in df:
        df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    elif "release_year" not in df:
        df["release_year"] = np.nan
    if "runtime" not in df:
        df["runtime"] = np.nan
    df["release_year_display"] = df["release_year"]
    df["runtime_display"] = df["runtime"]
    outlier_counts, missing_numeric = {}, {}
    for col in ("runtime", "release_year"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if col == "runtime":
            # A runtime of 0 minutes is a missing value, not a real measurement.
            zero_runtime = int((df[col] <= 0).sum())
            df.loc[df[col] <= 0, col] = np.nan
        missing_numeric[col] = int(df[col].isna().sum())
        low, high = df[col].quantile([.01, .99])
        outlier_counts[col] = int(((df[col] < low) | (df[col] > high)).sum())
        df[col] = df[col].clip(low, high)
        median = df[col].median()
        df[col] = df[col].fillna(0 if pd.isna(median) else median)
    df = df.reset_index(drop=True)
    stats = {"input_rows": initial_rows, "clean_rows": int(len(df)), "duplicates_removed": int(duplicates_removed),
             "missing_overview_filled": missing_overview, "zero_runtime_treated_as_missing": zero_runtime,
             "removed_without_genres_or_title": removed_without_genres_or_title,
             "removed_without_cast_or_director": removed_without_cast_or_director,
             "no_genres": no_genres, "missing_numeric_filled": missing_numeric,
             "outliers_clipped": outlier_counts, "outlier_method": "clip to 1st-99th percentile",
             "keywords_used": keywords_used, "credits_used": credits_used,
             "movies_with_keywords": int(df["keywords_list"].map(bool).sum()),
             "movies_with_cast": int(df["cast_names"].map(bool).sum()),
             "movies_with_directors": int(df["director_names"].map(bool).sum()),
             "genre_counts": pd.Series([g for row in df.genres_list for g in row]).value_counts().to_dict()}
    return df, stats


def build_features(df: pd.DataFrame, max_features: int = 12000):
    text = TfidfVectorizer(stop_words="english", max_features=max_features, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    text_matrix = text.fit_transform(df["content"])
    svd = TruncatedSVD(n_components=25, n_iter=7, random_state=42)
    text_latent = normalize(svd.fit_transform(text_matrix))
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df["genres_list"])
    # Genres are multilabel features, so balance their influence instead of
    # duplicating movies. Square-root inverse-frequency weights moderately
    # boost rare tags while keeping the average genre-feature weight at 1.
    genre_counts = np.maximum(genre_matrix.sum(axis=0).astype(float), 1.0)
    genre_weights = np.sqrt(genre_counts.max() / genre_counts)
    genre_weights /= genre_weights.mean()
    genre_matrix = normalize(genre_matrix * genre_weights)
    numeric_scaler = StandardScaler().fit(df[["runtime", "release_year"]].astype(float))
    numeric = normalize(numeric_scaler.transform(df[["runtime", "release_year"]].astype(float))) * 0.12
    # Keep text and genre blocks separate so their relative influence can be
    # adjusted while selecting K-Means with the course evaluation metric.
    matrix = np.column_stack([text_latent, genre_matrix, numeric]).astype(np.float32)
    return matrix, {"vectorizer": text, "genre_encoder": mlb,
                    "svd": svd,
                    "numeric_scaler": numeric_scaler,
                    "genre_weights": dict(zip(mlb.classes_.tolist(), genre_weights.tolist())),
                    "text_feature_count": text_latent.shape[1],
                    "genre_feature_count": genre_matrix.shape[1]}


def name_clusters(df: pd.DataFrame, labels) -> dict[int, str]:
    """Readable cluster names from over-represented genres (lift) and era."""
    labels = np.asarray(labels)
    total = len(df)
    global_counts = Counter(g for row in df.genres_list for g in row)
    names, used = {}, Counter()
    for cluster in sorted(set(labels)):
        if cluster == -1:
            names[-1] = "Unassigned (noise)"
            continue
        part = df.iloc[np.flatnonzero(labels == cluster)]
        counts = Counter(g for row in part.genres_list for g in row)
        scored = []
        for genre, count in counts.items():
            share = count / len(part)
            if share >= 0.10:
                scored.append((share * share / (global_counts[genre] / total), genre))
        top = [g for _, g in sorted(scored, reverse=True)[:2]]
        name = " & ".join(top) if top else "Mixed Stories"
        median_year = part["release_year"].median()
        if median_year <= 1975:
            name = "Classic " + name
        elif median_year >= 2008:
            name = "Modern " + name
        used[name] += 1
        names[int(cluster)] = name if used[name] == 1 else f"{name} ({used[name]})"
    return names


def save_cluster_profiles(df: pd.DataFrame, labels, names, vectorizer, output_path: Path):
    """Save names, keywords, genres, sizes, and example titles per cluster."""
    text_matrix = vectorizer.transform(df["content"])
    terms = vectorizer.get_feature_names_out()
    rows = []
    labels = np.asarray(labels)
    for cluster in sorted(set(labels)):
        indexes = np.flatnonzero(labels == cluster)
        mean_tfidf = np.asarray(text_matrix[indexes].mean(axis=0)).ravel()
        top_terms = terms[np.argsort(mean_tfidf)[::-1][:8]]
        genre_counts = Counter(g for values in df.iloc[indexes]["genres_list"] for g in values)
        top_genres = [name for name, _ in genre_counts.most_common(5)]
        part = df.iloc[indexes]
        rows.append({"cluster": int(cluster), "cluster_name": names[int(cluster)], "films": int(len(indexes)),
                     "median_year": int(part.release_year.median()), "median_runtime": int(part.runtime.median()),
                     "top_genres": ", ".join(top_genres), "top_terms": ", ".join(top_terms),
                     "example_titles": " | ".join(part.sort_values("title")["title"].astype(str).head(5).tolist())})
    pd.DataFrame(rows).to_csv(output_path, index=False)


def safe_metrics(X, labels):
    labels = np.asarray(labels)
    keep = labels != -1
    X, labels = X[keep], labels[keep]
    count = len(set(labels))
    if count < 2 or count >= len(labels):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    sample = np.arange(len(labels))
    if len(sample) > 5000:
        sample = np.random.RandomState(42).choice(sample, 5000, replace=False)
    return {"silhouette": float(silhouette_score(X[sample], labels[sample])),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels))}


class GenreBlockWeight(BaseEstimator, TransformerMixin):
    """Scale the balanced genre feature block before distance-based clustering."""

    def __init__(self, text_feature_count: int, genre_feature_count: int, genre_strength: float = 1.0):
        self.text_feature_count = text_feature_count
        self.genre_feature_count = genre_feature_count
        self.genre_strength = genre_strength

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        weighted = np.asarray(X, dtype=np.float32).copy()
        start = self.text_feature_count
        stop = start + self.genre_feature_count
        weighted[:, start:stop] *= self.genre_strength
        return normalize(weighted)


def grid_silhouette(estimator, X, y=None):
    """Scorer for K-Means: silhouette of the held-out fold under the fitted model."""
    labels = estimator.predict(X)
    if len(np.unique(labels)) < 2:
        return -1.0
    return float(silhouette_score(X, labels, sample_size=min(1500, len(labels)), random_state=42))


def refit_silhouette(estimator, X, y=None):
    """Scorer for models without predict(): cluster the held-out fold, then score it.
    Noise (DBSCAN label -1) is penalised so 'cluster almost nothing' cannot win."""
    labels = clone(estimator).fit_predict(X)
    keep = labels != -1
    if len(set(labels[keep])) < 2 or keep.mean() < 0.5:
        return -1.0
    Xk, lk = X[keep], labels[keep]
    sil = silhouette_score(Xk, lk, sample_size=min(1500, len(lk)) if len(lk) > 1500 else None, random_state=42)
    return float(sil * keep.mean())


MAX_NOISE_FOR_WINNER = 0.10
MIN_CLUSTERS, MAX_CLUSTERS = 4, 15  # a human must be able to read and label every group


def tune_and_compare(X, kmeans_search, seed=42):
    """GridSearchCV for every model family, then evaluate each tuned model on all rows."""
    cv = KFold(n_splits=3, shuffle=True, random_state=seed)
    grids = {
        "DBSCAN": (DBSCAN(), {"eps": [0.6, 0.7, 0.8], "min_samples": [5, 10, 20]}),
        "Gaussian Mixture": (GaussianMixture(random_state=seed, n_init=2, reg_covar=1e-4),
                             {"n_components": [4, 6, 8, 10, 12, 15], "covariance_type": ["spherical", "diag", "full"]}),
        "Agglomerative": (AgglomerativeClustering(), {"n_clusters": [4, 6, 8, 10, 12, 15], "linkage": ["ward", "average", "complete"]}),
        "Bisecting K-Means (bonus)": (BisectingKMeans(n_init=5, random_state=seed, bisecting_strategy="largest_cluster"),
                                      {"n_clusters": [4, 6, 8, 10, 12, 15]}),
    }
    tuned = {"K-Means": (KMeans(n_clusters=int(kmeans_search.best_params_["cluster__n_clusters"]), n_init=15, random_state=seed),
                         kmeans_search.best_score_, {"k": int(kmeans_search.best_params_["cluster__n_clusters"])},
                         len(kmeans_search.cv_results_["params"]))}
    for name, (est, grid) in grids.items():
        search = GridSearchCV(est, grid, scoring=refit_silhouette, cv=cv, n_jobs=1, refit=False, error_score=-1.0)
        search.fit(X)
        tuned[name] = (clone(est).set_params(**search.best_params_), float(search.best_score_), search.best_params_,
                       len(search.cv_results_["params"]))
    rows, fitted = [], {}
    for name, (est, cv_score, params, n_candidates) in tuned.items():
        labels = est.fit_predict(X)
        scores = safe_metrics(X, labels)
        noise = float(np.mean(labels == -1))
        fitted[name] = (est, labels)
        rows.append({"model": name, "clusters": len(set(labels) - {-1}), "noise_fraction": noise,
                     "parameters": ", ".join(f"{k}={v}" for k, v in params.items()),
                     "grid_candidates": n_candidates, "cv_score": float(cv_score), **scores})
    table = pd.DataFrame(rows)
    eligible = table[(table.noise_fraction <= MAX_NOISE_FOR_WINNER) & table.silhouette.notna()
                     & table.clusters.between(MIN_CLUSTERS, MAX_CLUSTERS)]
    winner = eligible.sort_values("silhouette", ascending=False).iloc[0]["model"]
    table["selected"] = table.model.eq(winner)
    return table, winner, fitted


def two_d_map(X, seed=42):
    """2-D PCA projection used by the app's interactive atlas."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=seed).fit(X)
    return pca.transform(X), pca


def run(input_path: Path, output_dir: Path, sample_size=8000, seed=42):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(input_path, low_memory=False)
    keywords_file = input_path.with_name("keywords.csv")
    if keywords_file.exists() and "keywords" not in raw.columns:
        raw["id"] = pd.to_numeric(raw["id"], errors="coerce")
        raw = raw.merge(load_keywords(keywords_file), on="id", how="left")
        print(f"Merged keywords from {keywords_file.name}")
    credits_file = input_path.with_name("credits.csv")
    if credits_file.exists() and not {"cast", "crew"}.issubset(raw.columns):
        raw["id"] = pd.to_numeric(raw["id"], errors="coerce")
        raw = raw.merge(load_credits(credits_file), on="id", how="left")
        print(f"Merged cast and director details from {credits_file.name}")
    clean, stats = clean_movies(raw)
    if sample_size and len(clean) > sample_size:
        clean = clean.sample(sample_size, random_state=seed).reset_index(drop=True)
    X, encoders = build_features(clean)
    # 1) GridSearchCV tunes K-Means: number of clusters and the genre block weight.
    kmeans_search = GridSearchCV(
        Pipeline([("genre_weight", GenreBlockWeight(encoders["text_feature_count"], encoders["genre_feature_count"])),
                  ("cluster", KMeans(n_init=10, random_state=seed))]),
        {"genre_weight__genre_strength": [1.0, 1.5, 2.0, 2.5, 3.0], "cluster__n_clusters": [4, 6, 8, 10, 12, 15]},
        scoring=grid_silhouette, cv=KFold(n_splits=3, shuffle=True, random_state=seed), n_jobs=1, refit=True,
    )
    kmeans_search.fit(X)
    genre_strength = float(kmeans_search.best_params_["genre_weight__genre_strength"])
    balanced_X = GenreBlockWeight(encoders["text_feature_count"], encoders["genre_feature_count"], genre_strength).transform(X)
    # 2) GridSearchCV for the other model families, then compare all of them fairly.
    metrics, final_name, fitted = tune_and_compare(balanced_X, kmeans_search, seed)
    metrics.to_csv(output_dir / "model_comparison.csv", index=False)
    final_model, final_labels = fitted[final_name]
    final_row = metrics[metrics.model == final_name].iloc[0]
    final_scores = {k: float(final_row[k]) for k in ("silhouette", "davies_bouldin", "calinski_harabasz")}
    # Models without predict() (e.g. Agglomerative) assign new films to the nearest cluster centre.
    assigner = final_model if hasattr(final_model, "predict") else NearestCentroid().fit(balanced_X[final_labels != -1], final_labels[final_labels != -1])
    names = name_clusters(clean, final_labels)
    coords, pca = two_d_map(balanced_X, seed)
    pd.DataFrame({"title": clean.title, "cluster": final_labels, "cluster_name": [names[int(c)] for c in final_labels],
                  "overview": clean.overview, "genres": clean.genres_list.map(lambda x: ", ".join(x)),
                  "keywords": clean.keywords_list.map(lambda x: ", ".join(x)),
                  "cast": clean.cast_names.map(lambda x: ", ".join(x)),
                  "director": clean.director_names.map(lambda x: ", ".join(x)),
                  "release_year": clean.release_year_display, "runtime": clean.runtime_display,
                  "map_x": coords[:, 0], "map_y": coords[:, 1]}).to_csv(output_dir / "clustered_movies.csv", index=False)
    save_cluster_profiles(clean, final_labels, names, encoders["vectorizer"], output_dir / "cluster_profiles.csv")
    reason = (f"{final_name} has the highest Silhouette ({final_scores['silhouette']:.3f}) among the tuned models that are usable: "
              f"they assign at least {1 - MAX_NOISE_FOR_WINNER:.0%} of the films to a cluster and produce {MIN_CLUSTERS}-{MAX_CLUSTERS} "
              f"groups that a person can read and label. Silhouette is not comparable across very different numbers of clusters "
              f"or when many films are left as noise, so models outside those limits are listed but not eligible.")
    selection = {"final_model": final_name, "selected_k": int(final_row["clusters"]), "selection_reason": reason}
    joblib.dump({"model": assigner, "pca": pca, "cluster_names": names, **encoders, "genre_block_strength": genre_strength, **selection,
                 "selection_silhouette": float(kmeans_search.best_score_)}, output_dir / "movie_grouping.joblib")
    summary = {"cleaning": stats, "sampled_rows": len(clean), **selection,
               "selection_silhouette": float(kmeans_search.best_score_),
               "genre_weights": encoders["genre_weights"], "genre_block_strength": genre_strength,
               "grid_search": {"best_params": kmeans_search.best_params_, "best_cv_silhouette": float(kmeans_search.best_score_),
                               "cv_folds": 3, "candidates": len(kmeans_search.cv_results_["params"]),
                               "all_models": metrics[["model", "parameters", "grid_candidates", "cv_score"]].to_dict("records")},
               "final_metrics": final_scores}
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(metrics.sort_values("silhouette", ascending=False).drop(columns=["selected"]).to_string(index=False))
    print(f"\nWinner: {final_name} ({int(final_row['clusters'])} clusters) | silhouette={final_scores['silhouette']:.4f}")
    print(f"Artifacts saved to {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/movies_metadata.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--sample-size", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.input.exists():
        raise SystemExit(f"Dataset not found: {args.input}. Download movies_metadata.csv and place it in data/raw/ (see README.md).")
    run(args.input, args.output, args.sample_size, args.seed)


if __name__ == "__main__":
    main()





