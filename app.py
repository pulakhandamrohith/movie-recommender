from flask import Flask, render_template, request
from recommender import load_trained, recommend

app = Flask(__name__)

# Load data once on startup
movies = None
ALL_TITLES = []

def get_movies():
    global movies, ALL_TITLES
    if movies is None:
        movies, _ = load_trained()
        ALL_TITLES = sorted(movies["title"].tolist())
    return movies

@app.route("/", methods=["GET"])
def index():
    get_movies()
    return render_template("index.html", movie_list=ALL_TITLES)


@app.route("/recommend", methods=["POST"])
def recommend_route():
    get_movies()
    movie_title = request.form.get("selected_movie", "")
    recs = recommend(movie_title, top_n=10)
    return render_template(
        "results.html",
        movie_list=ALL_TITLES,
        base_movie=movie_title,
        recommendations=recs,
    )


if __name__ == "__main__":
    app.run(debug=True)
