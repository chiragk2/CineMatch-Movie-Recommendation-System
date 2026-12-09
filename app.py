from __future__ import annotations
import plotly.express as px

import html
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# CineMatch - Netflix-inspired Streamlit application
# Compatible with the artifacts created by the user's current
# preprocess.py: movies.pkl + vectors.npz (no model.pkl needed).
# ============================================================

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / "artifacts"

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"] {
    background: #080808 !important;
    color: #FFFFFF !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #101010 !important;
    border-right: 1px solid #650000 !important;
}

/* ALL TEXT */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp p,
.stApp label,
.stApp span,
.stApp li,
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* INPUT FIELDS */
.stTextInput input,
.stTextArea textarea {
    background: #181818 !important;
    color: #FFFFFF !important;
    border: 1px solid #650000 !important;
}

/* BUTTONS */
.stButton button {
    background: #800000 !important;
    color: #FFFFFF !important;
    border: 1px solid #A00000 !important;
    border-radius: 8px !important;
    width: 100%;
}

.stButton button:hover {
    background: #B00000 !important;
}

/* MOVIE POSTERS */
.stImage img,
[data-testid="stImage"] img {
    width: 100% !important;
    aspect-ratio: 2 / 3 !important;
    object-fit: cover !important;
    border-radius: 10px !important;
}

/* MOVIE CARD TEXT */
.movie-title {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    min-height: 48px;
    margin-top: 8px;
}

.movie-meta {
    color: #CCCCCC !important;
    font-size: 12px !important;
    min-height: 38px;
}

.movie-score {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    margin-bottom: 10px;
}

/* POSTER PLACEHOLDER */
.poster-placeholder {
    width: 100%;
    aspect-ratio: 2 / 3;
    background: #181818;
    border: 1px solid #700000;
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 12px;
    box-sizing: border-box;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: #181818 !important;
    border: 1px solid #333333 !important;
    border-radius: 10px !important;
    padding: 15px !important;
}

/* TABS */
.stTabs button,
.stTabs button * {
    color: #FFFFFF !important;
}

/* DIVIDERS */
hr {
    border-color: #383838 !important;
}

</style>
""", unsafe_allow_html=True)

# ------------------------- LOAD ARTIFACTS --------------------
@st.cache_resource(show_spinner="Loading CineMatch recommendation engine...")


def load_artifacts():
    movies_file = ARTIFACT_DIR / "movies.pkl"
    vectors_file = ARTIFACT_DIR / "vectors.npz"

    missing = [str(p) for p in (movies_file, vectors_file) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required artifacts are missing: " + ", ".join(missing)
            + ". Run preprocess.py once before starting the app."
        )

    with movies_file.open("rb") as f:
        movies = pickle.load(f)
    vectors = load_npz(vectors_file)

    # Ensure the movie rows and vector rows still line up.
    if len(movies) != vectors.shape[0]:
        raise ValueError(
            f"Movie/vector row mismatch: {len(movies)} movies and "
            f"{vectors.shape[0]} vector rows. Run preprocess.py again."
        )

    return movies.reset_index(drop=True), vectors


try:
    movies, vectors = load_artifacts()
except Exception as exc:
    st.error(f"CineMatch could not load its model files: {exc}")
    st.stop()

required_columns = ["id", "title", "overview", "genres", "release_date", "vote_average", "poster_path"]
for col in required_columns:
    if col not in movies.columns:
        movies[col] = "" if col in ("overview", "genres", "release_date", "poster_path") else 0

movies["title"] = movies["title"].fillna("Untitled").astype(str)
movies["poster_path"] = movies["poster_path"].fillna("").astype(str)
movies["genres"] = movies["genres"].fillna("").astype(str)
movies["overview"] = movies["overview"].fillna("").astype(str)
movies["vote_average"] = pd.to_numeric(movies["vote_average"], errors="coerce").fillna(0)
movies["vote_count"] = pd.to_numeric(movies.get("vote_count", 0), errors="coerce").fillna(0)

id_to_index = {int(mid): i for i, mid in enumerate(movies["id"].tolist())}

# ----------------------- SESSION STATE -----------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "selected_movie_id" not in st.session_state:
    st.session_state.selected_movie_id = None
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "home_recommendations" not in st.session_state:
    st.session_state.home_recommendations = []


# ------------------------ POSTER LOOKUP ----------------------
def tmdb_poster_url(path: Any) -> str | None:
    if isinstance(path, str) and path.strip().startswith("/"):
        return "https://image.tmdb.org/t/p/w500" + path.strip()
    return None


@st.cache_data(ttl=60 * 60 * 24 * 7, show_spinner=False)
def wikipedia_poster_url(title: str, year: str) -> str | None:
    """Fallback poster lookup without an API key. Uses Wikipedia page thumbnails."""
    title = str(title).strip()
    if not title:
        return None

    endpoint = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": "CineMatchMovieDiscovery/1.0 (educational project)"}
    query = f'{title} {year} film' if year and year != "N/A" else f"{title} film"
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 8,
        "prop": "pageimages|description",
        "piprop": "thumbnail",
        "pithumbsize": 500,
        "format": "json",
    }

    try:
        response = requests.get(endpoint, params=params, headers=headers, timeout=4)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        candidates = []
        title_key = title.casefold()

        for page in pages.values():
            thumb = page.get("thumbnail", {}).get("source")
            if not thumb:
                continue
            page_title = str(page.get("title", "")).casefold()
            description = str(page.get("description", "")).casefold()
            if "disambiguation" in page_title or "disambiguation" in description:
                continue

            score = 0
            if page_title == title_key:
                score += 5
            elif title_key in page_title or page_title in title_key:
                score += 3
            if any(word in description for word in ("film", "movie", "motion picture", "cinema")):
                score += 3
            candidates.append((score, thumb))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            # Require at least a title/film relevance signal to reduce wrong posters.
            if candidates[0][0] >= 3:
                return candidates[0][1]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
    return None


def movie_year(movie: pd.Series) -> str:
    value = str(movie.get("release_date", ""))
    return value[:4] if len(value) >= 4 and value[:4].isdigit() else "N/A"


def get_poster(movie: pd.Series) -> str | None:
    direct = tmdb_poster_url(movie.get("poster_path", ""))
    if direct:
        return direct
    return wikipedia_poster_url(str(movie.get("title", "")), movie_year(movie))


def prepare_posters(frame: pd.DataFrame) -> dict[int, str | None]:
    """Fetch a visible page of fallback posters concurrently to reduce waiting."""
    records = []
    for _, row in frame.iterrows():
        records.append((int(row["id"]), row))

    def lookup(item):
        mid, row = item
        return mid, get_poster(row)

    if not records:
        return {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        return dict(executor.map(lookup, records))


# ---------------------- RECOMMENDATIONS ----------------------
@st.cache_data(show_spinner=False)
def get_recommendation_indices(movie_index: int, count: int) -> tuple[tuple[int, float], ...]:
    # One query row against the sparse matrix: avoids the huge full similarity matrix.
    scores = cosine_similarity(vectors[movie_index], vectors).ravel()
    scores[movie_index] = -1
    top = scores.argsort()[::-1][:count]
    return tuple((int(i), float(scores[i])) for i in top)


def open_movie(movie_id: int):
    st.session_state.selected_movie_id = int(movie_id)
    st.session_state.page = "Movie Details"
    st.rerun()


def toggle_watchlist(movie_id: int):
    movie_id = int(movie_id)
    if movie_id in st.session_state.watchlist:
        st.session_state.watchlist.remove(movie_id)
    else:
        st.session_state.watchlist.append(movie_id)
    st.rerun()


# ------------------------ MOVIE CARDS ------------------------
def render_movie_grid(frame: pd.DataFrame, section_key: str, scores: dict[int, float] | None = None, columns: int = 5):
    frame = frame.head(20).copy()
    poster_map = prepare_posters(frame)
    cols = st.columns(columns)

    for i, (_, movie) in enumerate(frame.iterrows()):
        mid = int(movie["id"])
        with cols[i % columns]:
            poster = poster_map.get(mid)
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown(
                    '<div class="poster-placeholder"><div class="film-icon">🎬</div>'
                    f'<div class="film-name">{html.escape(str(movie["title"]))}</div>'
                    '<div class="small-muted">Movie artwork unavailable</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown(f'<div class="movie-title">{html.escape(str(movie["title"]))}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="movie-meta">{movie_year(movie)} &nbsp; • &nbsp; {html.escape(str(movie["genres"])[:38])}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="movie-score">★ {float(movie["vote_average"]):.1f}/10</div>',
                unsafe_allow_html=True,
            )
            if scores and mid in scores:
                st.caption(f"Metadata similarity: {scores[mid] * 100:.1f}%")

            if st.button("View movie", key=f"view_{section_key}_{mid}", use_container_width=True):
                open_movie(mid)

            saved = mid in st.session_state.watchlist
            if st.button(
                    "✓ In Watchlist" if saved else "+ Add to Watchlist",
                    key=f"save_{section_key}_{mid}",
                    use_container_width=True,
            ):
                toggle_watchlist(mid)


# ---------------------------- SIDEBAR ------------------------
st.sidebar.markdown(
    '<div class="brand">CINE<span>MATCH</span> 🎬</div>'
    '<div class="tagline">YOUR PERSONAL MOVIE UNIVERSE</div>',
    unsafe_allow_html=True,
)

pages = ["Home", "Discover", "Movie Details", "My Watchlist", "Analytics", "About Project"]
selected_page = st.sidebar.radio(
    "MENU",
    pages,
    index=pages.index(st.session_state.page),
)
if selected_page != st.session_state.page:
    st.session_state.page = selected_page
    st.rerun()

st.sidebar.divider()
st.sidebar.metric("Movies in collection", f"{len(movies):,}")
st.sidebar.metric("Watchlist", len(st.session_state.watchlist))
st.sidebar.caption("Powered by Python • NLP • Machine Learning")

# =============================== HOME ========================
if st.session_state.page == "Home":
    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker">CineMatch Originals</div>'
        '<h1>Find your next<br>favourite movie.</h1>'
        '<p>Discover films picked through content-based machine learning. Search, explore and build your personal watchlist.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Find a movie to get recommendations</div>', unsafe_allow_html=True)
    search_text = st.text_input("Search movie title", placeholder="Search Inception, Avatar, Batman...",
                                label_visibility="collapsed")
    if search_text.strip():
        matches = movies[movies["title"].str.contains(search_text.strip(), case=False, na=False)].head(25)
        if matches.empty:
            st.info("No matching movies found. Try another title.")
        else:
            chosen_id = st.selectbox(
                "Choose a movie",
                matches["id"].astype(int).tolist(),
                format_func=lambda
                    mid: f"{movies.iloc[id_to_index[int(mid)]]['title']} ({movie_year(movies.iloc[id_to_index[int(mid)]])})",
            )
            recommendation_count = st.slider("Number of recommendations", 5, 15, 10)
            if st.button("Get my recommendations", use_container_width=True):
                st.session_state.selected_movie_id = int(chosen_id)
                st.session_state.recommendation_count = recommendation_count
                st.session_state.page = "Movie Details"
                st.rerun()

    st.markdown('<div class="section-title">Popular with movie fans</div>', unsafe_allow_html=True)
    popular = movies.sort_values(["vote_count", "vote_average"], ascending=False).head(10)
    render_movie_grid(popular, "home_popular", columns=5)

    st.markdown('<div class="section-title">Top rated picks</div>', unsafe_allow_html=True)
    top_rated = movies[movies["vote_count"] >= 100].sort_values("vote_average", ascending=False).head(10)
    render_movie_grid(top_rated, "home_rated", columns=5)

# ============================== DISCOVER =====================
elif st.session_state.page == "Discover":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">Explore the catalogue</div><h1>Discover something<br>great tonight.</h1><p>Filter the TMDB collection by title, genre and rating.</p></div>',
        unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        query = st.text_input("Movie title", placeholder="Search by title")
    with c2:
        sort_by = st.selectbox("Sort by", ["Most popular", "Highest rated", "Title A–Z", "Newest"])

    genres = sorted({g.strip() for value in movies["genres"].dropna() for g in str(value).split(",") if g.strip()})
    c1, c2 = st.columns([2, 1])
    with c1:
        selected_genres = st.multiselect("Genres", genres)
    with c2:
        min_rating = st.slider("Minimum rating", 0.0, 10.0, 0.0, 0.5)

    filtered = movies.copy()
    if query.strip():
        filtered = filtered[filtered["title"].str.contains(query.strip(), case=False, na=False)]
    if selected_genres:
        filtered = filtered[filtered["genres"].apply(lambda val: all(g in str(val) for g in selected_genres))]
    filtered = filtered[filtered["vote_average"] >= min_rating]

    if sort_by == "Most popular":
        filtered = filtered.sort_values("vote_count", ascending=False)
    elif sort_by == "Highest rated":
        filtered = filtered.sort_values("vote_average", ascending=False)
    elif sort_by == "Title A–Z":
        filtered = filtered.sort_values("title")
    else:
        filtered = filtered.sort_values("release_date", ascending=False)

    st.caption(f"{len(filtered):,} movies found")
    page_size = 20
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page_num = st.number_input("Result page", min_value=1, max_value=total_pages, value=1, step=1)
    start = (page_num - 1) * page_size
    render_movie_grid(filtered.iloc[start:start + page_size], f"discover_{page_num}", columns=5)

# =========================== MOVIE DETAILS ===================
elif st.session_state.page == "Movie Details":
    movie_id = st.session_state.selected_movie_id
    if movie_id is None or int(movie_id) not in id_to_index:
        st.info("Choose a movie from Home or Discover to see its details and recommendations.")
    else:
        idx = id_to_index[int(movie_id)]
        movie = movies.iloc[idx]
        poster = get_poster(movie)
        left, right = st.columns([1, 2])

        with left:
            if poster:
                st.image(poster, use_container_width=True)
            else:
                st.markdown(
                    f'<div class="poster-placeholder"><div class="film-icon">🎬</div><div class="film-name">{html.escape(str(movie["title"]))}</div></div>',
                    unsafe_allow_html=True)
            saved = int(movie_id) in st.session_state.watchlist
            if st.button("✓ Remove from Watchlist" if saved else "+ Add to Watchlist", use_container_width=True):
                toggle_watchlist(int(movie_id))

        with right:
            st.markdown('<div class="detail-panel">', unsafe_allow_html=True)
            st.markdown(f"## {html.escape(str(movie['title']))}")
            st.markdown(
                f'<div class="small-muted">{movie_year(movie)} &nbsp; • &nbsp; {html.escape(str(movie["genres"]))}</div>',
                unsafe_allow_html=True)
            st.markdown("### Overview")
            st.write(movie["overview"] or "No overview is available for this title.")
            m1, m2, m3 = st.columns(3)
            m1.metric("TMDB rating", f"{float(movie['vote_average']):.1f}/10")
            runtime = movie.get("runtime")
            m2.metric("Runtime",
                      f"{int(runtime)} min" if pd.notna(runtime) and str(runtime) not in ("", "<NA>") else "N/A")
            m3.metric("Release year", movie_year(movie))
            st.markdown("**Director**")
            st.write(movie.get("director", "") or "Not available")
            st.markdown("**Cast**")
            st.write(movie.get("cast", "") or "Not available")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Because you selected this movie</div>', unsafe_allow_html=True)
        rec_count = st.slider("How many recommendations?", 5, 15, int(st.session_state.get("recommendation_count", 10)),
                              key=f"rec_count_{movie_id}")
        recommendations = get_recommendation_indices(idx, rec_count)
        rec_indices = [i for i, _ in recommendations]
        rec_scores = {int(movies.iloc[i]["id"]): score for i, score in recommendations}
        render_movie_grid(movies.iloc[rec_indices], f"recommend_{movie_id}", scores=rec_scores, columns=5)

# ============================== WATCHLIST ====================
elif st.session_state.page == "My Watchlist":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">Your saved collection</div><h1>My Watchlist.</h1><p>Your next movie night starts here.</p></div>',
        unsafe_allow_html=True)
    saved = movies[movies["id"].astype(int).isin(st.session_state.watchlist)]
    if saved.empty:
        st.info("Your watchlist is empty. Add movies from Home, Discover or Movie Details.")
    else:
        st.caption(f"{len(saved)} saved movies")
        render_movie_grid(saved, "watchlist", columns=5)




# ============================== ANALYTICS ==============================

elif st.session_state.page == "Analytics":

    st.markdown(
        '<div class="hero">'
        '<div class="hero-kicker">Explore the data</div>'
        '<h1>Movie insights.</h1>'
        '<p>Discover trends, ratings and audience engagement across CineMatch.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    # DATA PREPARATION
    ratings = pd.to_numeric(
        movies["vote_average"], errors="coerce"
    ).dropna()

    votes = pd.to_numeric(
        movies["vote_count"], errors="coerce"
    ).fillna(0)

    years = pd.to_numeric(
        movies["release_date"].fillna("").astype(str).str[:4],
        errors="coerce"
    )

    genre_values = (
        movies["genres"]
        .fillna("")
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )

    genre_values = genre_values[
        (genre_values != "") &
        (genre_values.str.lower() != "nan")
        ]

    # KPI CARDS
    a, b, c, d = st.columns(4)

    a.metric("Total Movies", f"{len(movies):,}")
    b.metric("Average Rating", f"{ratings.mean():.2f}/10")
    c.metric("Total Genres", f"{genre_values.nunique():,}")
    d.metric("Total Votes", f"{votes.sum():,.0f}")


    # COMMON CHART THEME

    def style_chart(fig, height=420):

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#080808",
            plot_bgcolor="#151515",
            font=dict(
                family="Inter",
                color="#FFFFFF",
                size=14
            ),
            title=dict(
                font=dict(color="#FFFFFF", size=20),
                x=0.02
            ),
            height=420,
            autosize=True,
            margin=dict(l=75, r=35, t=65, b=65),
            showlegend=False,
            hoverlabel=dict(
                bgcolor="#252525",
                bordercolor="#B00000",
                font_color="#FFFFFF"
            )
        )

        fig.update_xaxes(
            showgrid=True,
            gridcolor="#383838",
            zeroline=False,
            showline=True,
            linecolor="#FFFFFF",
            tickfont=dict(color="#FFFFFF", size=14),
            title_font=dict(color="#FFFFFF", size=15),
            automargin=True
        )

        fig.update_yaxes(
            showgrid=True,
            gridcolor="#383838",
            zeroline=False,
            showline=True,
            linecolor="#FFFFFF",
            tickfont=dict(color="#FFFFFF", size=14),
            title_font=dict(color="#FFFFFF", size=15),
            automargin=True
        )

        fig.update_annotations(
            font=dict(color="#FFFFFF")
        )

        return fig



    # -------------------------------------------------
    # 1. RATING DISTRIBUTION
    # -------------------------------------------------

    st.markdown("### Rating Distribution")

    rating_data = (
        ratings.round()
        .value_counts()
        .sort_index()
        .rename_axis("Rating")
        .reset_index(name="Movie Count")
    )

    fig_rating = px.bar(
        rating_data,
        x="Rating",
        y="Movie Count",
        color_discrete_sequence=["#B00000"]
    )

    fig_rating.update_traces(
        marker_line_width=0,
        hovertemplate="Rating: %{x}<br>Movies: %{y}<extra></extra>"
    )

    st.plotly_chart(
        style_chart(fig_rating),
        use_container_width=True,
        config={"displayModeBar": False},
        key="analytics_chart_1"
    )

    # -------------------------------------------------
    # 2. RELEASE TIMELINE
    # -------------------------------------------------

    st.markdown("### Movie Release Timeline")

    year_data = (
        years.dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Year")
        .reset_index(name="Movie Count")
    )

    fig_year = px.area(
        year_data,
        x="Year",
        y="Movie Count",
        color_discrete_sequence=["#B00000"]
    )

    fig_year.update_traces(
        line=dict(width=3, color="#B00000"),
        fillcolor="rgba(176,0,0,0.25)",
        hovertemplate="Year: %{x}<br>Movies: %{y}<extra></extra>"
    )

    st.plotly_chart(
        style_chart(fig_year),
        use_container_width=True,
        config={"displayModeBar": False},
        key="analytics_chart_2"
    )


    # -------------------------------------------------
    # 2. RELEASE TIMELINE
    # -------------------------------------------------



    st.markdown("### Movie Release Timeline")

    year_data = (
        years.dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("Year")
        .reset_index(name="Movie Count")
    )

    fig_year = px.area(
        year_data,
        x="Year",
        y="Movie Count",
        color_discrete_sequence=["#E50914"]
    )

    fig_year.update_traces(
        line=dict(width=3, color="#E50914"),
        fillcolor="rgba(229,9,20,0.22)",
        hovertemplate="Year: %{x}<br>Movies: %{y}<extra></extra>"
    )

    fig_year = style_chart(fig_year)

    st.plotly_chart(
        fig_year,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # -------------------------------------------------
    # 3. GENRE ANALYSIS
    # -------------------------------------------------

    st.markdown("### Genre Popularity")

    genre_data = (
        genre_values.value_counts()
        .head(12)
        .sort_values()
        .rename_axis("Genre")
        .reset_index(name="Movie Count")
    )

    fig_genre = px.bar(
        genre_data,
        x="Movie Count",
        y="Genre",
        orientation="h",
        color_discrete_sequence=["#B20710"]
    )

    fig_genre.update_traces(
        hovertemplate="%{y}<br>Movies: %{x}<extra></extra>"
    )

    fig_genre = style_chart(fig_genre, height=430)

    st.plotly_chart(
        fig_genre,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # -------------------------------------------------
    # 4. AUDIENCE ENGAGEMENT
    # -------------------------------------------------

    st.markdown("### Audience Engagement Analysis")

    engagement = movies[
        ["title", "vote_average", "vote_count"]
    ].copy()

    engagement["Rating"] = pd.to_numeric(
        engagement["vote_average"], errors="coerce"
    )

    engagement["Votes"] = pd.to_numeric(
        engagement["vote_count"], errors="coerce"
    )

    engagement = engagement.dropna(
        subset=["Rating", "Votes"]
    )

    engagement = engagement[engagement["Votes"] > 0]

    fig_engagement = px.scatter(
        engagement,
        x="Votes",
        y="Rating",
        hover_name="title",
        color_discrete_sequence=["#E50914"],
        opacity=0.65,
        log_x=True
    )

    fig_engagement.update_traces(
        marker=dict(size=8),
        hovertemplate="<b>%{hovertext}</b><br>"
                      "Votes: %{x}<br>"
                      "Rating: %{y}<extra></extra>"
    )

    fig_engagement.update_layout(
        xaxis_title="Vote Count (Log Scale)",
        yaxis_title="TMDB Rating"
    )

    fig_engagement = style_chart(
        fig_engagement, height=420
    )

    st.plotly_chart(
        fig_engagement,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # -------------------------------------------------
    # 5. TOP RATED MOVIES
    # -------------------------------------------------

    st.markdown("### Top Rated Movies")

    top_data = movies.copy()

    top_data["rating_num"] = pd.to_numeric(
        top_data["vote_average"], errors="coerce"
    )

    top_data["votes_num"] = pd.to_numeric(
        top_data["vote_count"], errors="coerce"
    )

    top = (
        top_data[top_data["votes_num"] >= 100]
        .dropna(subset=["rating_num"])
        .sort_values("rating_num", ascending=False)
        .head(10)
        .sort_values("rating_num", ascending=True)
    )

    fig_top = px.bar(
        top,
        x="rating_num",
        y="title",
        orientation="h",
        color_discrete_sequence=["#E50914"],
        hover_data=["votes_num"]
    )

    fig_top.update_layout(
        xaxis_title="TMDB Rating",
        yaxis_title="Movie Title"
    )

    fig_top = style_chart(fig_top, height=430)

    st.plotly_chart(
        fig_top,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # DATA TABLE
    st.markdown("### Movie Performance Overview")

    st.dataframe(
        top_data[
            ["title", "vote_average", "vote_count", "release_date"]
        ].sort_values(
            "vote_average", ascending=False
        ).head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "CineMatch Insights | Statistics calculated from the TMDB dataset."
    )

# ============================== ABOUT ==========================
if st.session_state.page == "About Project":
    st.markdown(
        '<div class="hero"><div class="hero-kicker">About the project</div>'
        '<h1>CineMatch.</h1>'
        '<p>A content-based movie discovery and recommendation platform.</p></div>',
        unsafe_allow_html=True
    )

st.markdown("### How it works")

st.write(
    "CineMatch analyses movie genres, keywords, top cast, directors, "
    "language and plot descriptions to identify similar titles."
)

st.markdown("### Technology stack")

st.write(
    "Python • Pandas • Scikit-learn • NLTK • SciPy • Streamlit"
)

st.caption(
    "Similarity is metadata similarity, not a prediction of personal taste."
)

st.divider()
