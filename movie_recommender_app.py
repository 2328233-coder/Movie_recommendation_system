"""
🎬 Movie Recommendation System — Streamlit App
Supports: CatBoost, XGBoost, SVM, Neural Network
Memory-efficient: uses chunked reading for large ratings.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 CineAI Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL BLACK AESTHETIC CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Root & background ── */
  :root {
    --bg:        #0a0a0a;
    --surface:   #111111;
    --card:      #161616;
    --border:    #2a2a2a;
    --accent:    #e50914;
    --accent2:   #f5a623;
    --text:      #e8e8e8;
    --muted:     #666666;
    --font:      'Segoe UI', system-ui, sans-serif;
  }

  html, body, [data-testid="stAppViewContainer"],
  [data-testid="stApp"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font);
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
  }
  [data-testid="stSidebar"] * { color: var(--text) !important; }

  /* Headers */
  h1 { color: var(--accent) !important; letter-spacing: 2px; }
  h2, h3 { color: var(--text) !important; }

  /* Buttons */
  .stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 0.6rem 2rem !important;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  /* Selectbox / Slider labels */
  label, .stSelectbox label, .stSlider label {
    color: var(--text) !important;
  }

  /* Selectbox dropdown */
  [data-baseweb="select"] > div {
    background: var(--card) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
  }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 1rem !important;
  }
  [data-testid="stMetricValue"] { color: var(--accent2) !important; font-size: 1.6rem !important; }
  [data-testid="stMetricLabel"] { color: var(--muted) !important; }

  /* DataFrames */
  .stDataFrame { border: 1px solid var(--border) !important; border-radius: 6px; }
  thead tr th {
    background: var(--surface) !important;
    color: var(--accent) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 1px;
  }
  tbody tr { background: var(--card) !important; color: var(--text) !important; }
  tbody tr:hover { background: #1e1e1e !important; }

  /* Info / Warning / Error boxes */
  .stAlert { background: var(--card) !important; border: 1px solid var(--border) !important; }

  /* Progress bar */
  .stProgress > div > div > div { background: var(--accent) !important; }

  /* Divider */
  hr { border-color: var(--border) !important; }

  /* Movie card */
  .movie-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    transition: border-color 0.2s;
  }
  .movie-card:hover { border-left-color: var(--accent2); }
  .movie-title { color: var(--text); font-size: 1rem; font-weight: 600; margin: 0; }
  .movie-meta  { color: var(--muted); font-size: 0.78rem; margin-top: 4px; }
  .star        { color: var(--accent2); }

  /* Section title */
  .section-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.4rem;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
DATA_DIR = "."          # put CSVs in same folder as this script
SAMPLE_ROWS = 500_000   # rows of ratings.csv to load (memory guard)
CACHE_FILE  = "ratings_sample.parquet"

MODELS = {
    "CatBoost":      "catboost",
    "XGBoost":       "xgboost",
    "SVM":           "svm",
    "Neural Network":"neural",
}

# ─────────────────────────────────────────────
# DATA LOADERS  (cached)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_movies(path: str) -> pd.DataFrame:
    return pd.read_csv(path, usecols=["movieId", "title", "genres"])

@st.cache_data(show_spinner=False)
def load_ratings_sample(path: str, n: int) -> pd.DataFrame:
    """Load only `n` rows from a potentially huge ratings.csv — avoids MemoryError."""
    if os.path.exists(CACHE_FILE):
        return pd.read_parquet(CACHE_FILE)

    chunks, read = [], 0
    for chunk in pd.read_csv(
        path,
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
        chunksize=100_000,
    ):
        chunks.append(chunk)
        read += len(chunk)
        if read >= n:
            break

    df = pd.concat(chunks, ignore_index=True).iloc[:n]
    df.to_parquet(CACHE_FILE, index=False)
    return df

@st.cache_data(show_spinner=False)
def build_user_item_matrix(ratings: pd.DataFrame):
    """Pivot to user×movie matrix (sparse-friendly via pivot_table)."""
    mat = ratings.pivot_table(
        index="userId", columns="movieId", values="rating", fill_value=0
    )
    return mat

# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def build_features(ratings: pd.DataFrame, movies: pd.DataFrame):
    """Build (user_id, movie_id, features...) for ML models."""
    # aggregate stats per movie
    movie_stats = ratings.groupby("movieId")["rating"].agg(
        mean_rating="mean", rating_count="count", rating_std="std"
    ).reset_index().fillna(0)

    # aggregate stats per user
    user_stats = ratings.groupby("userId")["rating"].agg(
        user_mean="mean", user_count="count"
    ).reset_index()

    df = ratings.merge(movie_stats, on="movieId").merge(user_stats, on="userId")

    # genre one-hot (from movies table)
    movies_g = movies.copy()
    genres_dummies = movies_g["genres"].str.get_dummies(sep="|")
    movies_g = pd.concat([movies_g[["movieId"]], genres_dummies], axis=1)
    df = df.merge(movies_g, on="movieId", how="left").fillna(0)

    feature_cols = [
        "mean_rating", "rating_count", "rating_std",
        "user_mean", "user_count",
    ] + list(genres_dummies.columns)

    X = df[feature_cols].astype("float32").values
    y = (df["rating"] >= 4.0).astype(int).values   # binary: liked or not
    return X, y, df[["userId", "movieId"]]

# ─────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────
def train_model(model_key: str, X_train, y_train):
    if model_key == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.1,
            loss_function="Logloss", verbose=0, random_seed=42,
            task_type="CPU",
        )
    elif model_key == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, verbosity=0,
        )
    elif model_key == "svm":
        from sklearn.svm import LinearSVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", LinearSVC(max_iter=2000, random_state=42)),
        ])
    elif model_key == "neural":
        from sklearn.neural_network import MLPClassifier
        model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=200,
            random_state=42,
            early_stopping=True,
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown model: {model_key}")

    model.fit(X_train, y_train)
    return model

# ─────────────────────────────────────────────
# COLLABORATIVE-FILTER RECOMMENDER
# ─────────────────────────────────────────────
def collab_recommend(user_id: int, mat: pd.DataFrame, movies: pd.DataFrame, n: int = 10):
    """Simple cosine-similarity collaborative filtering."""
    from sklearn.metrics.pairwise import cosine_similarity

    if user_id not in mat.index:
        return pd.DataFrame()

    user_vec   = mat.loc[[user_id]].values
    all_vecs   = mat.values
    sims       = cosine_similarity(user_vec, all_vecs)[0]
    sim_series = pd.Series(sims, index=mat.index).drop(user_id).nlargest(20)

    # weighted average of similar users' ratings
    rated_by_user   = set(mat.columns[mat.loc[user_id] > 0])
    candidate_cols  = [c for c in mat.columns if c not in rated_by_user]

    if not candidate_cols:
        return pd.DataFrame()

    neighbor_mat = mat.loc[sim_series.index, candidate_cols]
    weights      = sim_series.values.reshape(-1, 1)
    pred_scores  = (neighbor_mat.values * weights).sum(axis=0) / (weights.sum() + 1e-9)
    scores       = pd.Series(pred_scores, index=candidate_cols).nlargest(n)

    result = movies[movies["movieId"].isin(scores.index)].copy()
    result["pred_score"] = result["movieId"].map(scores)
    return result.sort_values("pred_score", ascending=False)

# ─────────────────────────────────────────────
# UI  ── SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    st.markdown('<p class="section-title">Data</p>', unsafe_allow_html=True)
    data_dir = st.text_input("CSV folder path", value=".")
    sample_size = st.select_slider(
        "Ratings sample size",
        options=[50_000, 100_000, 200_000, 500_000, 1_000_000],
        value=200_000,
    )

    st.markdown("---")
    st.markdown('<p class="section-title">Model</p>', unsafe_allow_html=True)
    chosen_model_label = st.selectbox("Select ML Model", list(MODELS.keys()))
    chosen_model_key   = MODELS[chosen_model_label]

    st.markdown("---")
    st.markdown('<p class="section-title">Recommendation</p>', unsafe_allow_html=True)
    mode = st.radio("Mode", ["Collaborative Filter", "ML Model (Content)"], index=0)
    top_n = st.slider("Top N results", 5, 20, 10)

    st.markdown("---")
    load_btn  = st.button("🚀 Load Data", use_container_width=True)
    train_btn = st.button("🧠 Train Model", use_container_width=True)

# ─────────────────────────────────────────────
# UI  ── MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("""
<h1 style='text-align:center; font-size:2.4rem; padding-bottom:0;'>
    🎬 CineAI Recommender
</h1>
<p style='text-align:center; color:#666; letter-spacing:3px; font-size:0.8rem;
          text-transform:uppercase; margin-top:0;'>
    Powered by CatBoost · XGBoost · SVM · Neural Network
</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key in ["ratings", "movies", "model_obj", "X", "y", "meta"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
if load_btn:
    ratings_path = os.path.join(data_dir, "ratings.csv")
    movies_path  = os.path.join(data_dir, "movies.csv")

    if not os.path.exists(ratings_path):
        st.error(f"❌ ratings.csv not found at: `{ratings_path}`")
    elif not os.path.exists(movies_path):
        st.error(f"❌ movies.csv not found at: `{movies_path}`")
    else:
        with st.spinner("Loading movies…"):
            st.session_state.movies = load_movies(movies_path)
        with st.spinner(f"Loading {sample_size:,} ratings (chunked — no MemoryError)…"):
            st.session_state.ratings = load_ratings_sample(ratings_path, sample_size)
        st.success("✅ Data loaded!")

# ─────────────────────────────────────────────
# SHOW STATS
# ─────────────────────────────────────────────
if st.session_state.ratings is not None and st.session_state.movies is not None:
    ratings = st.session_state.ratings
    movies  = st.session_state.movies

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ratings",  f"{len(ratings):,}")
    c2.metric("Unique Users",   f"{ratings['userId'].nunique():,}")
    c3.metric("Unique Movies",  f"{ratings['movieId'].nunique():,}")
    c4.metric("Avg Rating",     f"{ratings['rating'].mean():.2f} ⭐")

    st.markdown("---")

# ─────────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────────
if train_btn:
    if st.session_state.ratings is None:
        st.warning("⚠️ Load data first!")
    else:
        with st.spinner(f"Building features…"):
            X, y, meta = build_features(st.session_state.ratings, st.session_state.movies)
            st.session_state.X    = X
            st.session_state.y    = y
            st.session_state.meta = meta

        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, roc_auc_score

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        with st.spinner(f"Training **{chosen_model_label}**… (this may take a moment)"):
            model = train_model(chosen_model_key, X_tr, y_tr)
            st.session_state.model_obj = model

        y_pred = model.predict(X_te)
        acc    = accuracy_score(y_te, y_pred)

        try:
            proba  = model.predict_proba(X_te)[:, 1]
            auc    = roc_auc_score(y_te, proba)
        except Exception:
            auc = None

        st.success(f"✅ **{chosen_model_label}** trained!")
        mc1, mc2 = st.columns(2)
        mc1.metric("Accuracy", f"{acc:.4f}")
        if auc:
            mc2.metric("AUC-ROC", f"{auc:.4f}")

# ─────────────────────────────────────────────
# RECOMMENDATION PANEL
# ─────────────────────────────────────────────
st.markdown("## 🎯 Get Recommendations")
st.markdown('<p class="section-title">Enter User ID</p>', unsafe_allow_html=True)

col_input, col_btn = st.columns([3, 1])
with col_input:
    user_id_input = st.number_input("User ID", min_value=1, step=1, value=1, label_visibility="collapsed")
with col_btn:
    rec_btn = st.button("Recommend 🎬", use_container_width=True)

if rec_btn:
    if st.session_state.ratings is None:
        st.warning("⚠️ Load data first!")
    else:
        ratings = st.session_state.ratings
        movies  = st.session_state.movies
        uid     = int(user_id_input)

        if mode == "Collaborative Filter":
            with st.spinner("Running collaborative filter…"):
                mat   = build_user_item_matrix(ratings)
                recs  = collab_recommend(uid, mat, movies, top_n)

            if recs.empty:
                st.info(f"No recommendations for user {uid}. Try a different user ID.")
            else:
                st.markdown(f"### 🍿 Top {top_n} for User **{uid}** (Collaborative Filter)")
                for _, row in recs.iterrows():
                    score_bar = "█" * int(row["pred_score"] * 10 / (recs["pred_score"].max() + 1e-9))
                    st.markdown(f"""
                    <div class="movie-card">
                      <p class="movie-title">🎬 {row['title']}</p>
                      <p class="movie-meta">
                        <span class="star">{score_bar}</span>
                        &nbsp;|&nbsp; {row['genres'].replace('|', ' · ')}
                      </p>
                    </div>
                    """, unsafe_allow_html=True)

        else:  # ML Model
            if st.session_state.model_obj is None:
                st.warning("⚠️ Train a model first!")
            else:
                from sklearn.metrics.pairwise import cosine_similarity

                model = st.session_state.model_obj
                # score all movies the user hasn't rated
                user_rated = set(ratings[ratings["userId"] == uid]["movieId"])
                candidates = movies[~movies["movieId"].isin(user_rated)].copy()

                # build synthetic feature rows for each candidate
                movie_stats = ratings.groupby("movieId")["rating"].agg(
                    mean_rating="mean", rating_count="count", rating_std="std"
                ).reset_index().fillna(0)
                user_stats = ratings[ratings["userId"] == uid]["rating"].agg(
                    ["mean", "count"]
                )
                user_mean  = float(user_stats["mean"]) if len(user_stats) else 3.5
                user_count = int(user_stats["count"])  if len(user_stats) else 0

                genres_all = movies["genres"].str.get_dummies(sep="|").columns.tolist()
                genres_dummies_cand = candidates["genres"].str.get_dummies(sep="|")
                for g in genres_all:
                    if g not in genres_dummies_cand:
                        genres_dummies_cand[g] = 0
                genres_dummies_cand = genres_dummies_cand[genres_all]

                cand_feats = candidates.merge(movie_stats, on="movieId", how="left").fillna(0)
                X_cand = np.hstack([
                    cand_feats[["mean_rating", "rating_count", "rating_std"]].values,
                    np.full((len(cand_feats), 1), user_mean),
                    np.full((len(cand_feats), 1), user_count),
                    genres_dummies_cand.values,
                ]).astype("float32")

                try:
                    scores = model.predict_proba(X_cand)[:, 1]
                except Exception:
                    scores = (model.predict(X_cand) == 1).astype(float)

                candidates = candidates.copy()
                candidates["ml_score"] = scores
                top_recs = candidates.nlargest(top_n, "ml_score")

                st.markdown(f"### 🍿 Top {top_n} for User **{uid}** ({chosen_model_label})")
                for _, row in top_recs.iterrows():
                    pct = int(row["ml_score"] * 100)
                    st.markdown(f"""
                    <div class="movie-card">
                      <p class="movie-title">🎬 {row['title']}</p>
                      <p class="movie-meta">
                        <span class="star">{'█' * (pct // 10)}</span>
                        &nbsp;{pct}% match &nbsp;|&nbsp; {row['genres'].replace('|', ' · ')}
                      </p>
                    </div>
                    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#333; font-size:0.75rem; letter-spacing:2px;'>
    CINEAI · MOVIELENS · CATBOOST · XGBOOST · SVM · NEURAL NETWORK
</p>
""", unsafe_allow_html=True)
