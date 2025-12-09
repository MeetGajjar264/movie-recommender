import streamlit as st
from model import get_movie_list, get_recommendations

# ---------- PAGE CONFIG ----------

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered",
)

# ---------- TITLE & DESCRIPTION ----------

st.title("🎬 Movie Recommendation System")
st.write(
    """
Select a movie you like and get recommendations based on:

- **Genres** (content-based filtering)  
- **Ratings pattern** (collaborative filtering)  
- **Overall popularity** (top-rated movies)
"""
)

# ---------- INPUTS ----------

movie_list = get_movie_list()
selected_movie = st.selectbox("🎞️ Choose a movie:", movie_list)

method = st.radio(
    "📌 Recommendation method:",
    ("Genre-based", "Ratings-based (collaborative)", "Popular (Top Rated)"),
)

top_n = st.slider("How many recommendations do you want?", 5, 20, 10)

# ---------- ACTION BUTTON ----------

if st.button("🔍 Recommend"):
    if method == "Genre-based":
        recs = get_recommendations(selected_movie, method="genre", top_n=top_n)
    elif method == "Ratings-based (collaborative)":
        recs = get_recommendations(selected_movie, method="ratings", top_n=top_n)
    else:
        recs = get_recommendations(selected_movie, method="popular", top_n=top_n)

    st.subheader("📽️ Recommendations:")

    if recs is None or recs.empty:
        st.warning("No recommendations found. Try another movie or method.")
    else:
        # Nice formatting: limit decimals if 'score' or 'rating_mean' present
        if "score" in recs.columns:
            recs["score"] = recs["score"].round(4)
        if "rating_mean" in recs.columns:
            recs["rating_mean"] = recs["rating_mean"].round(2)

        st.table(recs)
