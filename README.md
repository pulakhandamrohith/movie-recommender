# 🎬 Content-Based Movie Recommendation System

An **end-to-end content-based movie recommendation system** built using **Machine Learning**, **Flask**, and **scikit-learn**, and deployed on **Render**.

🌐 **Live Application**: https://movie-recommender-z2zw.onrender.com

This application recommends movies similar to a selected movie by analyzing **textual metadata** such as **genres, overview, cast, crew, and keywords**. The project demonstrates a complete **full-stack ML workflow**, starting from raw data processing to cloud deployment.

## 📊 Dataset Used

The project uses a movie metadata dataset stored locally in this repository as: movies.csv

The dataset contains both structured and unstructured information about movies. Only the columns relevant for **content-based filtering** are used.

Columns used in the model:
- title  
- genres  
- overview  
- keywords  
- cast  
- crew  

These fields capture both **story-level** and **people-level** information, enabling meaningful similarity comparisons between movies.

## 🧠 Machine Learning & Recommendation Logic

All selected text-based features (genres, overview, keywords, cast, crew) are combined into a single text representation per movie. This combined text is transformed into numerical vectors using **CountVectorizer (Bag of Words)** with stop-word removal.

A **cosine similarity matrix** is computed between all movie vectors to measure how similar movies are in feature space.

To improve performance and avoid retraining on every request, the processed movie data is saved as `movies.pkl` and the cosine similarity matrix is saved as `similarity.pkl`. These files are reused across requests.

Recommendation flow:
1. User selects a movie title  
2. The corresponding movie index is identified  
3. Similarity scores are retrieved from the cosine similarity matrix  
4. Top N most similar movies (excluding the selected movie) are selected  
5. Recommendations are displayed along with similarity scores  

## 🖥️ Backend, Frontend & Deployment

The backend is built using **Flask** and follows a **lazy-loading architecture**.

Routes:
- `/` (GET): Loads trained data. If `movies.pkl` or `similarity.pkl` are missing, the model is trained automatically using `movies.csv`. All movie titles are sent to the frontend.
- `/recommend` (POST): Accepts the selected movie from the form, calls the recommendation logic, and returns recommended movies to the results page.

The frontend is built using HTML and CSS:
- `index.html` → movie selection dropdown  
- `results.html` → recommended movies with similarity scores  
- `style.css` → dark-themed, clean UI styling  

The application is deployed on **Render (Free Tier)** using `requirements.txt` for dependency management and a `Procfile` (`web: gunicorn app:app`) for production startup.

On the first request after deployment or cold start, the application processes `movies.csv`, builds the model, and saves the `.pkl` files. Subsequent requests use cached models for faster responses.

## 🧪 Tech Stack

Python · Flask · scikit-learn · pandas · numpy · HTML · CSS · Gunicorn · Render
