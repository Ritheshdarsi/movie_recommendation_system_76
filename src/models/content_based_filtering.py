"""
Content-Based Filtering implementation for Movie Recommendation System
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import warnings
warnings.filterwarnings('ignore')

class ContentBasedFiltering:
    def __init__(self, max_features=5000, stop_words='english', ngram_range=(1, 2)):
        self.max_features = max_features
        self.stop_words = stop_words
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words=stop_words,
            ngram_range=ngram_range
        )
        self.similarity_matrix = None
        self.movies_df = None
        self.feature_matrix = None

    def fit(self, movies_df):
        """Fit content-based filtering model"""
        self.movies_df = movies_df.copy()
        self._prepare_content_features()
        self.feature_matrix = self.tfidf_vectorizer.fit_transform(self.movies_df['combined_features'])
        self.similarity_matrix = linear_kernel(self.feature_matrix, self.feature_matrix)
        print(f"Content-based model fitted with {len(self.movies_df)} movies")

    def _prepare_content_features(self):
        """Prepare and combine content features"""
        self.movies_df['genres_processed'] = self.movies_df['genres'].str.replace('|', ' ').str.lower()
        if 'year' not in self.movies_df.columns:
            self.movies_df['year'] = self.movies_df['title'].str.extract(r'\((\d{4})\)')
        self.movies_df['title_clean'] = self.movies_df['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.lower()
        self.movies_df['combined_features'] = (
            self.movies_df['genres_processed'].fillna('') + ' ' +
            self.movies_df['title_clean'].fillna('')
        ).fillna('')

    def get_movie_recommendations(self, movie_id, n_recommendations=10):
        """Get recommendations based on movie similarity"""
        if self.similarity_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")

        movie_mask = self.movies_df['movieId'] == movie_id
        if not movie_mask.any():
            return []

        movie_idx = self.movies_df[movie_mask].index[0]
        sim_scores = list(enumerate(self.similarity_matrix[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:]

        recommendations = []
        for i, (idx, score) in enumerate(sim_scores[:n_recommendations]):
            movie = self.movies_df.iloc[idx]
            recommendations.append({
                'movieId': movie['movieId'],
                'title': movie['title'],
                'genres': movie['genres'],
                'similarity_score': score
            })
        return recommendations

    def get_user_recommendations(self, user_id, ratings_df, n_recommendations=10):
        """Get recommendations for a user"""
        user_ratings = ratings_df[(ratings_df['userId'] == user_id) & (ratings_df['rating'] >= 4.0)]

        if user_ratings.empty:
            return self.movies_df.head(n_recommendations).to_dict('records')

        all_recommendations = {}
        for _, rating in user_ratings.iterrows():
            movie_recs = self.get_movie_recommendations(rating['movieId'], 20)
            for rec in movie_recs:
                movie_id = rec['movieId']
                if movie_id not in user_ratings['movieId'].values:
                    if movie_id in all_recommendations:
                        all_recommendations[movie_id]['score'] += rec['similarity_score']
                    else:
                        all_recommendations[movie_id] = rec

        recommendations = list(all_recommendations.values())
        recommendations.sort(key=lambda x: x.get('score', 0), reverse=True)
        return recommendations[:n_recommendations]