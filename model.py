import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- LOAD DATA ----------

# Make sure movies.csv and ratings.csv are in the same folder as this file
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# ---------- BASIC STATS (USED BY MULTIPLE METHODS) ----------

movie_rating_count = ratings.groupby("movieId")["rating"].count().rename("rating_count")
movie_rating_mean = ratings.groupby("movieId")["rating"].mean().rename("rating_mean")

movie_stats = pd.concat([movie_rating_count, movie_rating_mean], axis=1).reset_index()

# ---------- POPULARITY-BASED RECOMMENDER ----------

def get_popular_movies(min_ratings: int = 100, top_n: int = 10) -> pd.DataFrame:
    """
    Recommend globally popular movies based on average rating and rating count.
    """
    popular = (
        movie_stats[movie_stats["rating_count"] >= min_ratings]
        .sort_values("rating_mean", ascending=False)
        .head(top_n)
    )

    popular = popular.merge(movies, on="movieId")

    return popular[["title", "rating_mean", "rating_count"]]


# ---------- CONTENT-BASED (GENRES) RECOMMENDER ----------

# Clean genres and build a vector space
movies["genres"] = movies["genres"].fillna("")

# Use '|' as separator between genres
cv = CountVectorizer(tokenizer=lambda x: x.split("|"))
genres_matrix = cv.fit_transform(movies["genres"])

# Cosine similarity between all movies
cosine_sim = cosine_similarity(genres_matrix)

# Map movie title -> index in movies DataFrame
# drop_duplicates to avoid issues if same title appears multiple times
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()


def recommend_by_genre(title: str, top_n: int = 10) -> pd.DataFrame:
    """
    Recommend movies with similar genres to the given title.
    """
    if title not in indices:
        return pd.DataFrame(columns=["title", "genres"])

    idx = indices[title]

    # (movie_index, similarity_score)
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity (high to low) and skip the first one (same movie)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

    movie_indices = [i[0] for i in sim_scores]
    result = movies.iloc[movie_indices][["title", "genres"]].reset_index(drop=True)

    return result


# ---------- COLLABORATIVE FILTERING (RATINGS-BASED) ----------

# User x Movie rating matrix
ratings_matrix = ratings.pivot_table(
    index="userId", columns="movieId", values="rating"
)


def recommend_by_ratings(
    title: str, min_ratings: int = 100, top_n: int = 10
) -> pd.DataFrame:
    """
    Recommend movies based on similar rating patterns (item-item collaborative filtering).
    """
    # Find movieId for the given title
    match = movies[movies["title"] == title]
    if match.empty:
        return pd.DataFrame(columns=["title", "score", "rating_count"])

    movie_id = match["movieId"].iloc[0]

    # If this movie doesn't appear in the rating matrix, we can't compute correlations
    if movie_id not in ratings_matrix.columns:
        return pd.DataFrame(columns=["title", "score", "rating_count"])

    # Ratings for the selected movie across users
    movie_ratings = ratings_matrix[movie_id]

    # Correlation with every other movie
    similar_to_movie = ratings_matrix.corrwith(movie_ratings)

    corr_df = pd.DataFrame(similar_to_movie, columns=["corr"])
    corr_df.dropna(inplace=True)

    # Attach rating counts (how many ratings each movie has)
    corr_df = corr_df.join(movie_rating_count)

    # Only keep movies that have enough ratings (more reliable)
    corr_df = corr_df[corr_df["rating_count"] >= min_ratings]

    # Remove the movie itself
    corr_df = corr_df[corr_df.index != movie_id]

    if corr_df.empty:
        return pd.DataFrame(columns=["title", "score", "rating_count"])

    # Add a weighted score: correlation * (rating_count normalized)
    max_count = corr_df["rating_count"].max()
    corr_df["score"] = corr_df["corr"] * (corr_df["rating_count"] / max_count)

    # Filter out perfect correlations (can be artifacts with small overlap)
    corr_df = corr_df[corr_df["corr"] < 0.9999]

    # Sort by score (not just raw correlation)
    corr_df = corr_df.sort_values("score", ascending=False).head(top_n)

    # Merge back titles
    corr_df = corr_df.reset_index().rename(columns={"index": "movieId"})
    corr_df = corr_df.merge(movies, on="movieId")

    # Final columns to show
    result = corr_df[["title", "score", "rating_count"]].reset_index(drop=True)

    return result


# ---------- PUBLIC API FOR APP ----------

def get_movie_list():
    """
    Return sorted list/array of all movie titles for dropdown.
    """
    return movies["title"].sort_values().unique()


def get_recommendations(title: str, method: str = "genre", top_n: int = 10) -> pd.DataFrame:
    """
    Unified interface for the Streamlit app.
    """
    method = method.lower()
    if method == "genre":
        return recommend_by_genre(title, top_n)
    elif method == "ratings":
        return recommend_by_ratings(title, top_n=top_n)
    elif method == "popular":
        return get_popular_movies(top_n=top_n)
    else:
        return pd.DataFrame()
