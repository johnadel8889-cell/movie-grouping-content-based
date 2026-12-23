"""Movie Atlas: interactive explorer for the content-based movie grouping project."""
from __future__ import annotations

import json
from collections import Counter
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import normalize

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
RESULTS, SUMMARY = DATA / "clustered_movies.csv", DATA / "run_summary.json"
COMPARISON, PROFILES, ARTIFACT = DATA / "model_comparison.csv", DATA / "cluster_profiles.csv", DATA / "movie_grouping.joblib"

PALETTE = ["#ff5d8f", "#ffb347", "#47e6b1", "#5cc8ff", "#a78bfa", "#f472b6", "#fde047", "#34d399",
           "#fb923c", "#60a5fa", "#c084fc", "#f87171", "#2dd4bf", "#e879f9", "#a3e635", "#38bdf8"]
BG, PANEL, LINE, TEXT, MUTED = "#f4f6fb", "#ffffff", "#e2e7f0", "#172239", "#66738b"

st.set_page_config(page_title="Movie Atlas", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { color-scheme: light; }
html, body, [class*="css"], .stApp { font-family: Inter, "Segoe UI", Arial, sans-serif; }
.stApp { background: radial-gradient(900px 440px at 85% -12%, #e7e3ff 0%, transparent 66%), radial-gradient(820px 430px at 5% 0%, #ffe7ef 0%, transparent 62%), #f4f6fb; color: #172239; }
header[data-testid="stHeader"] { background: rgba(244,246,251,.82); }
.block-container { max-width: 1500px; padding-top: 2.1rem; padding-bottom: 4rem; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#111b31 0%,#182542 100%); border-right: 1px solid #263553; }
section[data-testid="stSidebar"] * { color: #eef3ff; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div { background-color: #fff; border-color: #dbe2ef; }
section[data-testid="stSidebar"] [data-baseweb="select"] * { color: #25344f !important; }
section[data-testid="stSidebar"] [data-baseweb="tag"] { background-color: #d94e7d; }
section[data-testid="stSidebar"] [data-baseweb="tag"] * { color: #fff !important; }
section[data-testid="stSidebar"] [data-baseweb="slider"] { color: #f07198; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #bdc8dc; }
h1,h2,h3,h4 { font-family: Inter, "Segoe UI", Arial, sans-serif !important; letter-spacing: -.035em; color: #172239; }
.hero { padding: 1.15rem 0 .35rem; }
.hero .kicker { font-weight: 750; font-size: .72rem; letter-spacing: .22em; text-transform: uppercase; color: #b43d68; }
.hero h1 { font-size: 4rem; line-height: 1; margin: .45rem 0 .75rem; font-weight: 800; background: linear-gradient(95deg,#6c4ce8 0%,#d94e7d 54%,#f39a45 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #586781; font-size: 1.05rem; line-height: 1.7; max-width: 50rem; }
.stat-row { display: grid; grid-template-columns: repeat(4,1fr); gap: .9rem; margin: 1.3rem 0 1.6rem; }
.stat { background: rgba(255,255,255,.92); border: 1px solid #e1e6f0; border-radius: 18px; padding: 1rem 1.15rem; box-shadow: 0 8px 24px rgba(24,36,68,.055); }
.stat b { display: block; font-size: 1.8rem; font-weight: 780; letter-spacing: -.045em; color: #172239; }
.stat span { font-size: .69rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; color: #74819a; }
.card { background: linear-gradient(145deg,#fff,#f8f9fd); border: 1px solid #e2e7f0; border-radius: 22px; padding: 1.45rem 1.55rem; box-shadow: 0 14px 38px rgba(24,36,68,.075); }
.card .eyebrow { font-weight: 750; font-size: .68rem; letter-spacing: .18em; text-transform: uppercase; color: #7b8499; }
.card .title { font-weight: 780; font-size: 1.8rem; margin: .4rem 0 .65rem; line-height: 1.15; color: #172239; }
.card .plot { color: #4f5e78; line-height: 1.75; font-size: .96rem; }
.chip { display: inline-block; padding: .28rem .72rem; margin: 0 .35rem .35rem 0; border-radius: 999px; font-size: .77rem; font-weight: 600; border: 1px solid #e0e5ef; background: #f0f3f9; color: #465570; }
.chip.hot { border-color: transparent; color: #fff; font-weight: 700; }
.cluster-card { border-radius: 19px; padding: 1.2rem 1.25rem; border: 1px solid #e2e7f0; background: linear-gradient(155deg,#fff,#f9faff); min-height: 154px; position: relative; overflow: hidden; box-shadow: 0 9px 25px rgba(24,36,68,.06); transition: transform .18s ease, box-shadow .18s ease; }
.cluster-card:hover { transform: translateY(-3px); box-shadow: 0 16px 30px rgba(24,36,68,.11); }
.cluster-card:before { content: ""; position: absolute; inset: 0 0 auto 0; height: 5px; background: var(--c); }
.cluster-card h4 { margin: .5rem 0 .35rem; font-size: 1.15rem; color: #172239; }
.cluster-card small { color: #6b7890; line-height: 1.65; }
.result { border-radius: 23px; padding: 1.7rem; border: 1px solid var(--c); background: linear-gradient(145deg,#fff,#fafaff); box-shadow: 0 18px 48px rgba(24,36,68,.10),0 0 0 5px color-mix(in srgb,var(--c) 10%,transparent); }
.result .big { font-size: 2.35rem; font-weight: 800; color: var(--c); line-height: 1.12; }
div[data-testid="stTabs"] { margin-top: .45rem; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 700; color: #73809a; border-radius: 12px 12px 0 0; padding: .75rem 1rem; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #6946d8; border-bottom-color: #6946d8; }
div[data-testid="stPlotlyChart"],div[data-testid="stDataFrame"] { border-radius: 16px; }
.st-key-movie_search { background: linear-gradient(115deg,rgba(255,255,255,.98),rgba(249,247,255,.96)); border: 1px solid #e4e5f2; border-radius: 18px; padding: .85rem 1rem .55rem; margin: .25rem 0 1rem; box-shadow: 0 9px 24px rgba(37,43,78,.065); }
.st-key-movie_search [data-testid="stSelectbox"] label { font-size: .9rem; font-weight: 750; color: #35405b; margin-bottom: .4rem; }
.st-key-movie_search [data-baseweb="select"] > div { min-height: 3.1rem; border-radius: 13px; border: 1px solid #d9dff0; background: #fff; box-shadow: 0 2px 7px rgba(40,48,80,.035); transition: border-color .18s ease, box-shadow .18s ease; }
.st-key-movie_search [data-baseweb="select"] > div:hover { border-color: #9b86ed; box-shadow: 0 0 0 3px rgba(112,77,229,.09); }
.st-key-movie_search [data-baseweb="select"] input { font-size: .98rem; }
.st-key-movie_search [data-testid="stCaptionContainer"] { margin-top: -.15rem; color: #78839a; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e3e8f1; padding: .85rem 1rem; border-radius: 15px; box-shadow: 0 6px 18px rgba(24,36,68,.045); }
div[data-testid="stMetricLabel"] { color: #6c7890; }
.stButton > button,.stFormSubmitButton > button { min-height: 2.7rem; border-radius: 12px; border: 1px solid #dfe5ef; background: #fff; color: #263550; font-weight: 700; transition: .18s ease; }
.stButton > button:hover { border-color: #8b75e8; color: #5b3bc5; }
.stFormSubmitButton > button { background: linear-gradient(95deg,#704de5,#d94e7d); color: #fff; border: 0; box-shadow: 0 8px 18px rgba(112,77,229,.22); }
.stFormSubmitButton > button:hover { color: #fff; filter: brightness(1.04); border: 0; }
[data-testid="stAlert"] { border-radius: 14px; }
@media (max-width: 1100px) { .stat-row { grid-template-columns: repeat(2,minmax(0,1fr)); } .hero h1 { font-size: 2.75rem; } .block-container { padding-top: 1.3rem; } }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_tables():
    movies = pd.read_csv(RESULTS)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    comparison = pd.read_csv(COMPARISON) if COMPARISON.exists() else pd.DataFrame()
    profiles = pd.read_csv(PROFILES) if PROFILES.exists() else pd.DataFrame()
    return movies, summary, comparison, profiles


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(ARTIFACT) if ARTIFACT.exists() else None


def color_for(cluster: int) -> str:
    return "#6b6b80" if cluster < 0 else PALETTE[int(cluster) % len(PALETTE)]


def chips(items, color=None) -> str:
    style = f' style="background:{color}"' if color else ""
    cls = "chip hot" if color else "chip"
    return "".join(f'<span class="{cls}"{style}>{escape(str(i))}</span>' for i in items)


def split_genres(cell) -> list[str]:
    return [g.strip() for g in str(cell).split(",") if g.strip() and g.strip() != "nan"]


def atlas_figure(df: pd.DataFrame, names: dict, highlight=None, new_point=None, height=560):
    fig = go.Figure()
    for cluster, part in df.groupby("cluster"):
        fig.add_trace(go.Scattergl(
            x=part.map_x, y=part.map_y, mode="markers", name=f"{names.get(cluster, cluster)}",
            marker=dict(size=6, color=color_for(cluster), opacity=0.72, line=dict(width=0)),
            customdata=np.stack([part.title, part.release_year.map(lambda value: str(int(value)) if pd.notna(value) else "Year unknown"), part.genres], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<extra></extra>"))
    if highlight is not None:
        fig.add_trace(go.Scatter(x=[highlight.map_x], y=[highlight.map_y], mode="markers", name="Selected", showlegend=False,
                                 marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color="#ffffff", width=3)), hoverinfo="skip"))
    if new_point is not None:
        fig.add_trace(go.Scatter(x=[new_point[0]], y=[new_point[1]], mode="markers+text", name="Your movie", text=["Your movie"],
                                 textposition="top center", textfont=dict(color="#ffffff", size=14),
                                 marker=dict(size=26, symbol="star", color="#ffffff", line=dict(color="#ff5d8f", width=2))))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(visible=False), font=dict(color=TEXT),
                      legend=dict(bgcolor="rgba(255,255,255,.62)", bordercolor="rgba(226,231,240,.7)", borderwidth=1,
                                  font=dict(size=9, color=TEXT), itemsizing="constant", itemwidth=30,
                                  x=1, xanchor="right", y=1, yanchor="top"),
                      hoverlabel=dict(bgcolor=PANEL, font_color=TEXT, bordercolor=LINE), dragmode="pan")
    return fig


def bar_figure(labels, values, colors, height=300, fmt="{:.3f}"):
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker=dict(color=colors),
                           text=[fmt.format(v) if pd.notna(v) else "n/a" for v in values], textposition="outside",
                           textfont=dict(color=TEXT)))
    fig.update_layout(height=height, margin=dict(l=0, r=40, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False), yaxis=dict(autorange="reversed", color=TEXT), font=dict(color=TEXT))
    return fig


if not RESULTS.exists():
    st.title("Movie Atlas")
    st.info("Run the movie grouping pipeline first; setup instructions are in README.md.")
    st.code("python -m src.pipeline --input data/raw/movies_metadata.csv --output data/processed")
    st.stop()

movies, summary, comparison, profiles = load_tables()
bundle = load_bundle()
cleaning, final_metrics = summary.get("cleaning", {}), summary.get("final_metrics", {})
names = dict(zip(movies.cluster, movies.cluster_name)) if "cluster_name" in movies else {c: f"Cluster {c:02d}" for c in movies.cluster.unique()}
final_model = summary.get("final_model", "K-Means")
silhouette = final_metrics.get("silhouette", float("nan"))

# ---------------------------------------------------------------- sidebar filters
st.sidebar.markdown("### 🎛️ Filters")
cluster_options = sorted(names)
chosen_clusters = st.sidebar.multiselect("Groups (empty = all)", cluster_options, default=[], format_func=lambda c: names[c])
visible_clusters = chosen_clusters or cluster_options
all_genres = sorted({g for cell in movies.genres.dropna() for g in split_genres(cell)})
genre_filter = st.sidebar.selectbox("Genre", ["All genres", *all_genres])
known_years = movies.release_year.dropna()
if known_years.empty:
    known_years = pd.Series([1880, 2035])
y0, y1 = int(known_years.min()), int(known_years.max())
if y0 == y1:
    y1 = y0 + 1
year_range = st.sidebar.slider("Release era", y0, y1, (y0, y1))
st.sidebar.markdown("---")
st.sidebar.caption("Content-based only: plot, keywords, cast, director, genres, release year and runtime. No ratings or viewing history.")

view = movies[movies.cluster.isin(visible_clusters) & movies.release_year.between(*year_range)]
if genre_filter != "All genres":
    view = view[view.genres.fillna("").map(lambda cell: genre_filter in split_genres(cell))]

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero"><div class="kicker">Content-based movie grouping · Helwan ML</div>
<h1>Movie Atlas</h1>
<p>Thousands of films, grouped only by what they are about: their story, keywords, cast, director, genres, era and length. Every dot is a movie. Dots that sit close together share the same kind of story.</p></div>
<div class="stat-row">
<div class="stat"><b>{len(movies):,}</b><span>films mapped</span></div>
<div class="stat"><b>{movies.cluster.nunique()}</b><span>story groups</span></div>
<div class="stat"><b>{silhouette:.3f}</b><span>silhouette</span></div>
<div class="stat"><b>{escape(str(final_model))}</b><span>winning model</span></div></div>
""", unsafe_allow_html=True)

atlas_tab, groups_tab, catalog_tab, place_tab, lab_tab = st.tabs(["🗺️  Atlas", "🧩  Groups", "🎞️  Film catalog", "✨  Place a movie", "🧪  Model lab"])

# ---------------------------------------------------------------- atlas
with atlas_tab:
    st.markdown("""
    <style>
    @keyframes film-gather {
      0%, 12% { transform: translate(var(--start-x), var(--start-y)) scale(.75); opacity: .38; }
      46% { transform: translate(var(--mid-x), var(--mid-y)) scale(.9); opacity: .72; }
      76%, 92% { transform: translate(var(--end-x), var(--end-y)) scale(1.12); opacity: 1; }
      100% { transform: translate(var(--end-x), var(--end-y)) scale(1); opacity: 1; }
    }
    .film-gather-box { position: relative; height: 92px; margin: .2rem 0 1rem; overflow: hidden;
      border: 1px solid #e2e7f0; border-radius: 14px; background: linear-gradient(110deg,#fff,#f5f7fb); }
    .film-gather-label { position: absolute; left: 16px; top: 13px; color: #66738b; font-size: .78rem; font-weight: 650; }
    .film-dot { position: absolute; left: 54%; top: 50%; width: 9px; height: 9px; border-radius: 50%;
      background: var(--dot-color); box-shadow: 0 0 10px color-mix(in srgb,var(--dot-color),transparent 55%);
      animation: film-gather 3.8s cubic-bezier(.2,.7,.25,1) infinite alternate; }
    @media (prefers-reduced-motion: reduce) { .film-dot { animation: none; transform: translate(var(--end-x),var(--end-y)); opacity: 1; } }
    </style>
    <div class="film-gather-box" role="img" aria-label="Illustration showing film dots gathering into similarity groups">
      <span class="film-gather-label">Illustration · scattered films → content similarity → groups</span>
      <i class="film-dot" style="--dot-color:#ff5d8f;--start-x:-210px;--start-y:-22px;--mid-x:-75px;--mid-y:-9px;--end-x:65px;--end-y:-18px"></i>
      <i class="film-dot" style="--dot-color:#ff5d8f;--start-x:115px;--start-y:23px;--mid-x:27px;--mid-y:7px;--end-x:80px;--end-y:-8px"></i>
      <i class="film-dot" style="--dot-color:#ff5d8f;--start-x:-120px;--start-y:35px;--mid-x:-5px;--mid-y:15px;--end-x:94px;--end-y:7px"></i>
      <i class="film-dot" style="--dot-color:#ff5d8f;--start-x:190px;--start-y:-34px;--mid-x:68px;--mid-y:-14px;--end-x:110px;--end-y:18px"></i>
      <i class="film-dot" style="--dot-color:#5cc8ff;--start-x:-160px;--start-y:4px;--mid-x:-54px;--mid-y:1px;--end-x:-5px;--end-y:-20px"></i>
      <i class="film-dot" style="--dot-color:#5cc8ff;--start-x:160px;--start-y:37px;--mid-x:56px;--mid-y:15px;--end-x:10px;--end-y:-9px"></i>
      <i class="film-dot" style="--dot-color:#5cc8ff;--start-x:-60px;--start-y:-35px;--mid-x:-18px;--mid-y:-14px;--end-x:25px;--end-y:5px"></i>
      <i class="film-dot" style="--dot-color:#5cc8ff;--start-x:230px;--start-y:-18px;--mid-x:75px;--mid-y:-7px;--end-x:40px;--end-y:18px"></i>
      <i class="film-dot" style="--dot-color:#47e6b1;--start-x:-240px;--start-y:27px;--mid-x:-82px;--mid-y:11px;--end-x:135px;--end-y:-22px"></i>
      <i class="film-dot" style="--dot-color:#47e6b1;--start-x:80px;--start-y:-31px;--mid-x:27px;--mid-y:-12px;--end-x:150px;--end-y:-8px"></i>
      <i class="film-dot" style="--dot-color:#47e6b1;--start-x:-90px;--start-y:-5px;--mid-x:-30px;--mid-y:-2px;--end-x:164px;--end-y:8px"></i>
      <i class="film-dot" style="--dot-color:#47e6b1;--start-x:210px;--start-y:9px;--mid-x:70px;--mid-y:4px;--end-x:178px;--end-y:20px"></i>
    </div>
    """, unsafe_allow_html=True)
    if view.empty:
        st.warning("No films match these filters. Widen the era or pick another genre.")
    else:
        titles = sorted(view.title.astype(str).unique())
        with st.container(key="movie_search"):
            pick = st.selectbox("🔎 Search the movie catalog", ["— none —", *titles], index=0,
                                placeholder="Start typing a movie title…", help="Type any part of a title to find a film quickly.")
            st.caption(f"{len(titles):,} titles available · Type to search")
        selected = view[view.title == pick].iloc[0] if pick != "— none —" else None
        map_col, info_col = st.columns([2.1, 1], gap="large")
        with map_col:
            st.plotly_chart(atlas_figure(view, names, highlight=selected), width="stretch",
                            config={"scrollZoom": True, "displaylogo": False})
            st.caption("Scroll to zoom, drag to pan, click a legend entry to hide a group, double-click to isolate one.")
        with info_col:
            if selected is None:
                st.markdown(f'<div class="card"><div class="eyebrow">How to read this</div><div class="title">Every dot is a film</div>'
                            f'<div class="plot">The map squeezes the model\'s feature space into two dimensions. Colour is the group the model found. '
                            f'Pick a film on the left to see its neighbourhood, or use the sidebar to filter by group, genre and era.</div></div>',
                            unsafe_allow_html=True)
            else:
                cid = int(selected.cluster)
                color = color_for(cid)
                neighbours = view[(view.cluster == cid) & (view.title != selected.title)].copy()
                neighbours["d"] = (neighbours.map_x - selected.map_x) ** 2 + (neighbours.map_y - selected.map_y) ** 2
                neighbours = neighbours.sort_values("d").head(6)
                st.markdown(f"""<div class="card" style="border-color:{color}">
                  <div class="eyebrow">{escape(names[cid])}</div><div class="title">{escape(str(selected.title))}</div>
                  <div>{chips(split_genres(selected.genres)[:5])}</div>
                  <div class="eyebrow" style="margin:.5rem 0">{int(selected.release_year) if pd.notna(selected.release_year) else "Year unknown"} · {f"{int(selected.runtime)} min" if pd.notna(selected.runtime) else "Runtime unknown"}</div>
                  <div class="plot">{escape(str(selected.overview)[:420])}{'…' if len(str(selected.overview)) > 420 else ''}</div></div>""",
                            unsafe_allow_html=True)
                movie_cast = str(selected.get("cast", "")) if pd.notna(selected.get("cast", "")) else ""
                movie_director = str(selected.get("director", "")) if pd.notna(selected.get("director", "")) else ""
                movie_keywords = str(selected.get("keywords", "")) if pd.notna(selected.get("keywords", "")) else ""
                if movie_cast:
                    st.caption(f"Cast: {escape(movie_cast)}")
                if movie_director:
                    st.caption(f"Director: {escape(movie_director)}")
                if movie_keywords:
                    st.caption(f"Plot keywords: {escape(movie_keywords)}")
                st.markdown("##### Closest neighbours")
                for _, row in neighbours.iterrows():
                    st.markdown(f"**{escape(str(row.title))}** · {int(row.release_year) if pd.notna(row.release_year) else "Year unknown"}  \n<small style='color:{MUTED}'>{escape(str(row.genres))}</small>",
                                unsafe_allow_html=True)

# ---------------------------------------------------------------- groups
with groups_tab:
    st.subheader("The groups the model discovered")
    prof = profiles.set_index("cluster") if not profiles.empty else None
    cols = st.columns(2)
    for i, cid in enumerate(cluster_options):
        count = int((movies.cluster == cid).sum())
        genres_txt = ", ".join(prof.loc[cid].top_genres.split(", ")[:3]) if prof is not None and cid in prof.index else ""
        year_txt = f"median {int(prof.loc[cid].median_year)}" if prof is not None and cid in prof.index and "median_year" in prof else ""
        with cols[i % len(cols)]:
            st.markdown(f"""<div class="cluster-card" style="--c:{color_for(cid)}"><small>GROUP {cid:02d} · {count:,} films</small>
              <h4>{escape(names[cid])}</h4><small>{escape(genres_txt)}<br>{year_txt}</small></div>""", unsafe_allow_html=True)
            st.write("")
    st.markdown("---")
    detail = st.selectbox("Inspect a group", cluster_options, format_func=lambda c: names[c])
    part = movies[movies.cluster == detail]
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        genre_counts = Counter(g for cell in part.genres.dropna() for g in split_genres(cell)).most_common(8)
        st.plotly_chart(bar_figure([g for g, _ in genre_counts], [c for _, c in genre_counts], color_for(detail), fmt="{:.0f}"),
                        width="stretch", config={"displayModeBar": False})
    with right:
        row = prof.loc[detail] if prof is not None and detail in prof.index else None
        if row is not None:
            st.markdown(f"**What the stories talk about**<br>{chips(str(row.top_terms).split(', '), color_for(detail))}", unsafe_allow_html=True)
            st.markdown("**Example films**")
            for t in str(row.example_titles).split(" | "):
                st.markdown(f"• {escape(t)}")

# ---------------------------------------------------------------- film catalog
with catalog_tab:
    st.subheader("Film catalog and credits")
    st.caption("Browse every film used in the grouping. Search by title, actor, or director.")
    query = st.text_input("Search films, actors, or directors", key="catalog_search").strip()
    catalog = movies[["title", "cast", "director", "genres", "release_year", "cluster_name"]].copy()
    if query:
        match = (catalog.title.fillna("").str.contains(query, case=False, regex=False)
                 | catalog.cast.fillna("").str.contains(query, case=False, regex=False)
                 | catalog.director.fillna("").str.contains(query, case=False, regex=False))
        catalog = catalog[match]
    st.caption(f"{len(catalog):,} films shown · cast and director details are present for every listed film")
    st.dataframe(catalog, hide_index=True, width="stretch", height=560)

# ---------------------------------------------------------------- place a movie
PRESETS = {
    "🚀 Space thriller": ("Orbit Zero", "A crew of astronauts discovers a mysterious signal on a derelict station and must survive an alien presence while time runs out.", ["Science Fiction", "Thriller"], 2019, 118),
    "💍 Romantic comedy": ("Second Chances", "Two old friends reunite at a wedding in a small town, fall in love and learn that families can be messy and funny.", ["Romance", "Comedy"], 2015, 102),
    "🎞️ Music documentary": ("Loud Years", "A documentary following a band on tour with interviews, rehearsals and archival footage of the music scene.", ["Documentary", "Music"], 2012, 91),
    "🧸 Family animation": ("Pip and the Moon", "A cheerful little robot and his friends go on an adventure to bring the moon back to the village before bedtime.", ["Animation", "Family", "Adventure"], 2018, 86),
}


def apply_preset():
    choice = st.session_state.get("preset", "— choose —")
    if choice in PRESETS:
        t, p, g, y, r = PRESETS[choice]
        st.session_state.update(new_title=t, new_plot=p, new_genres=g, new_year=y, new_runtime=r)


with place_tab:
    st.subheader("Where would a new movie belong?")
    st.caption("Describe a film (real or invented). The fitted model turns it into the same features as the training films and assigns it to a group.")
    if bundle is None:
        st.warning("Model file not found. Run the pipeline first.")
    else:
        st.selectbox("⚡ Try an example", ["— choose —", *PRESETS], key="preset", on_change=apply_preset)
        known_genres = sorted(summary.get("genre_weights", {}).keys())
        with st.form("new_movie"):
            title = st.text_input("Movie title", key="new_title")
            plot = st.text_area("Plot summary", height=120, key="new_plot")
            keywords = st.text_input("Plot keywords (comma-separated)", key="new_keywords")
            cast = st.text_input("Main cast (comma-separated)", key="new_cast")
            director = st.text_input("Director", key="new_director")
            genres = st.multiselect("Genres", known_genres, key="new_genres")
            a, b = st.columns(2)
            year = a.number_input("Release year", 1880, 2035, 2020, key="new_year")
            runtime = b.number_input("Runtime (minutes)", 1, 500, 100, key="new_runtime")
            go_btn = st.form_submit_button("Find its group  →", width="stretch")
        if go_btn:
            if not plot.strip() or not genres or not cast.strip() or not director.strip():
                st.warning("Add a plot summary, at least one genre, cast names, and a director.")
            else:
                cast_text = " ".join(name.strip().replace(" ", "_") for name in cast.split(",") if name.strip())
                director_text = " ".join(name.strip().replace(" ", "_") for name in director.split(",") if name.strip())
                content_text = " ".join([plot.strip(), keywords.strip(), cast_text, director_text])
                text_latent = normalize(bundle["svd"].transform(bundle["vectorizer"].transform([content_text])))
                weights = np.array([bundle["genre_weights"].get(g, 1.0) for g in bundle["genre_encoder"].classes_])
                genre_block = normalize(bundle["genre_encoder"].transform([genres]) * weights)
                numeric = normalize(bundle["numeric_scaler"].transform(pd.DataFrame([[runtime, year]], columns=["runtime", "release_year"]))) * 0.12
                features = np.column_stack([text_latent, genre_block, numeric]).astype(np.float32)
                start = bundle["text_feature_count"]
                features[:, start:start + bundle["genre_feature_count"]] *= bundle["genre_block_strength"]
                features = normalize(features)
                cid = int(bundle["model"].predict(features)[0])
                point = bundle["pca"].transform(features)[0] if "pca" in bundle else None
                color = color_for(cid)
                members = movies[movies.cluster == cid]
                top_genres_new = [g for g, _ in Counter(g for cell in members.genres.dropna() for g in split_genres(cell)).most_common(4)]
                st.markdown(f"""<div class="result" style="--c:{color}"><div class="eyebrow">{escape(title.strip() or 'Your movie')} belongs to</div>
                  <div class="big">{escape(names.get(cid, f'Group {cid}'))}</div>
                  <div style="margin-top:.6rem">{chips(top_genres_new)}</div>
                  <div style="color:{MUTED};margin-top:.4rem">{len(members):,} films share this group · this is a similarity grouping, not a rating or quality prediction</div></div>""",
                            unsafe_allow_html=True)
                if point is not None:
                    st.plotly_chart(atlas_figure(movies, names, new_point=point, height=480), width="stretch",
                                    config={"scrollZoom": True, "displaylogo": False})
                    near = members.assign(d=(members.map_x - point[0]) ** 2 + (members.map_y - point[1]) ** 2).sort_values("d").head(5)
                    st.markdown("**Most similar films in this group:** " + " · ".join(escape(str(t)) for t in near.title))

# ---------------------------------------------------------------- model lab
with lab_tab:
    st.subheader("How the winning model was chosen")
    if not comparison.empty:
        table = comparison.sort_values("silhouette", ascending=False, na_position="last").reset_index(drop=True)
        win_color = [("#47e6b1" if row.get("selected", False) else "#5b5b78") for _, row in table.iterrows()]
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("##### Silhouette (higher is better)")
            st.plotly_chart(bar_figure(table.model, table.silhouette, win_color), width="stretch", config={"displayModeBar": False})
        with c2:
            st.markdown("##### Davies–Bouldin (lower is better)")
            st.plotly_chart(bar_figure(table.model, table.davies_bouldin, win_color), width="stretch", config={"displayModeBar": False})
        st.success(summary.get("selection_reason", f"{final_model} was selected."))
        dbscan_rows = table[table.model.eq("DBSCAN")]
        kmeans_rows = table[table.model.eq("K-Means")]
        agglomerative_rows = table[table.model.eq("Agglomerative")]
        if not dbscan_rows.empty and not kmeans_rows.empty:
            dbscan_row = dbscan_rows.iloc[0]
            kmeans_row = kmeans_rows.iloc[0]
            agglomerative_silhouette = (f" Agglomerative scored {agglomerative_rows.iloc[0].silhouette:.3f}."
                                        if not agglomerative_rows.empty else "")
            st.info(
                f"DBSCAN had the highest cross-validation score ({dbscan_row.cv_score:.3f}), but its final fit made "
                f"{int(dbscan_row.clusters)} groups, above the 15-group limit used for readable results. "
                f"Among eligible final fits, K-Means scored {kmeans_row.silhouette:.3f} Silhouette."
                f"{agglomerative_silhouette} The K-Means and Agglomerative final scores are close, so the gap alone "
                "does not show a large practical difference."
            )
        show = table.copy()
        show["noise_fraction"] = show.noise_fraction.map(lambda v: f"{v:.1%}")
        cols = [c for c in ["model", "parameters", "grid_candidates", "clusters", "noise_fraction", "cv_score", "silhouette", "davies_bouldin", "calinski_harabasz"] if c in show]
        st.dataframe(show[cols].round(3), hide_index=True, width="stretch")
        st.caption("Every model was tuned with 3-fold GridSearchCV before this comparison. DBSCAN's Silhouette ignores the films it leaves as noise.")
        with st.expander("Why does Silhouette use 5,000 films?"):
            st.write(
                "Each final model is fitted on all 8,000 films in the reproducible sample. "
                "Only the final Silhouette score is estimated on a seeded random sample of up to 5,000 assigned films, "
                "which reduces calculation time. The 5,000 films are an evaluation sample, not a smaller training set. "
                "Davies-Bouldin and Calinski-Harabasz use all assigned films."
            )
    st.markdown("---")
    st.markdown("##### Data preparation")
    m = st.columns(6)
    m[0].metric("Raw rows", f"{cleaning.get('input_rows', 0):,}")
    m[1].metric("Duplicates removed", f"{cleaning.get('duplicates_removed', 0):,}")
    m[2].metric("Zero runtimes fixed", f"{cleaning.get('zero_runtime_treated_as_missing', 0):,}")
    m[3].metric("Outliers clipped", f"{sum(cleaning.get('outliers_clipped', {}).values()):,}")
    m[4].metric("No cast/director", f"{cleaning.get('removed_without_cast_or_director', 0):,} excluded")
    m[5].metric("Films analysed", f"{summary.get('sampled_rows', len(movies)):,}")
    st.markdown("##### Film and group distributions")
    dist_left, dist_mid, dist_right = st.columns(3, gap="large")
    sizes = movies.groupby(["cluster", "cluster_name"], dropna=False).size().reset_index(name="films")
    sizes = sizes.sort_values("films", ascending=True)
    with dist_left:
        st.markdown("**Films per group**")
        st.plotly_chart(bar_figure(sizes.cluster_name, sizes.films,
                                   [color_for(int(c)) for c in sizes.cluster], height=420, fmt="{:.0f}"),
                        width="stretch", config={"displayModeBar": False})
    with dist_mid:
        st.markdown("**Release year distribution**")
        years = pd.to_numeric(movies.release_year, errors="coerce").dropna()
        fig = go.Figure(go.Histogram(x=years, nbinsx=24, marker_color="#5cc8ff"))
        fig.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Release year", yaxis_title="Films",
                          font=dict(color=TEXT), bargap=.05)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with dist_right:
        st.markdown("**Runtime distribution**")
        runtimes = pd.to_numeric(movies.runtime, errors="coerce").dropna()
        fig = go.Figure(go.Histogram(x=runtimes, nbinsx=24, marker_color="#ffb347"))
        fig.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Runtime (minutes)", yaxis_title="Films",
                          font=dict(color=TEXT), bargap=.05)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    weights = summary.get("genre_weights", {})
    if weights:
        with st.expander("Genre imbalance handling (inverse-frequency weights)"):
            wf = pd.Series(weights).sort_values()
            st.plotly_chart(bar_figure(list(wf.index), list(wf.values), "#ffb347", height=520, fmt="{:.2f}"), width="stretch", config={"displayModeBar": False})
    if not profiles.empty:
        with st.expander("Full cluster profiles"):
            st.dataframe(profiles, hide_index=True, width="stretch")

st.markdown(f'<div style="text-align:center;color:{MUTED};font-size:.75rem;margin-top:2rem">MOVIE ATLAS · INTERNAL CLUSTER METRICS ONLY · NO RATINGS OR WATCH HISTORY</div>', unsafe_allow_html=True)




