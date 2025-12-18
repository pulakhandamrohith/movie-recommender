import pandas as pd
import numpy as np
import pickle
import os

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = os.path.join("data", "movies.csv")
MOVIES_PKL = os.path.join("models", "movies.pkl")
SIM_PKL = os.path.join("models", "similarity.pkl")

def load_raw_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # Expect at least: id, title, genres, overview, keywords, cast, crew
    return df

def preprocess(df):
    # Fill NaNs
    for col in ["genres", "overview", "keywords", "cast", "crew"]:
        if col in df.columns:
            df[col] = df[col].fillna("")
        else:
            df[col] = ""

    # Simple text concat (you can parse JSON-like strings if your data has them)
    df["combined"] = (
        df["genres"].astype(str) + " " +
        df["overview"].astype(str) + " " +
        df["keywords"].astype(str) + " " +
        df["cast"].astype(str) + " " +
        df["crew"].astype(str)
    )
    # Keep only needed columns
    movies = df[["id", "title", "combined"]].reset_index(drop=True)
    return movies

def build_similarity_matrix(movies):
    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(movies["combined"])
    similarity = cosine_similarity(vectors)
    return similarity

def train_and_save():
    os.makedirs("models", exist_ok=True)

    df = load_raw_data()
    movies = preprocess(df)
    similarity = build_similarity_matrix(movies)

    with open(MOVIES_PKL, "wb") as f:
        pickle.dump(movies, f)
    with open(SIM_PKL, "wb") as f:
        pickle.dump(similarity, f)

    print("Training complete. Saved movies.pkl and similarity.pkl")

def load_trained():
    # If model files don't exist, build them
    if not os.path.exists(MOVIES_PKL) or not os.path.exists(SIM_PKL):
        train_and_save()

    with open(MOVIES_PKL, "rb") as f:
        movies = pickle.load(f)
    with open(SIM_PKL, "rb") as f:
        similarity = pickle.load(f)
    return movies, similarity

def recommend(movie_title, top_n=10):
    movies, similarity = load_trained()

    # Normalize title search
    titles = movies["title"].str.lower().str.strip()
    if movie_title.lower().strip() not in titles.values:
        return []

    idx = titles[titles == movie_title.lower().strip()].index[0]
    distances = list(enumerate(similarity[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

    recommended = []
    for i, score in distances:
        recommended.append(
            {
                "title": movies.iloc[i]["title"],
                "score": float(score),
            }
        )
    return recommended

if __name__ == "__main__":
    # Run once to build model files
    train_and_save()
