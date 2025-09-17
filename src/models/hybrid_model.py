"""
Hybrid Recommendation System combining Collaborative and Content-based filtering
"""
import pandas as pd
import numpy as np
from .collaborative_filtering import CollaborativeFiltering
from .content_based_filtering import ContentBasedFiltering
import warnings
warnings.filterwarnings('ignore')

class HybridRecommendationSystem:
    def __init__(self, cf_weight=0.6, cb_weight=0.4):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.collaborative_model = CollaborativeFiltering()
        self.content_based_model = ContentBasedFiltering()
        self.is_fitted = False

    def fit(self, ratings_df, movies_df, user_item_matrix=None):
        """Fit both collaborative and content-based models"""
        print("Fitting Hybrid Recommendation System...")

        # Fit collaborative filtering
        if user_item_matrix is not None:
            self.collaborative_model.fit(user_item_matrix)
        else:
            # Create user-item matrix from ratings
            user_item_matrix = ratings_df.pivot_table(
                index='userId', columns='movieId', values='rating', fill_value=0
            )
            self.collaborative_model.fit(user_item_matrix)

        # Fit content-based filtering
        self.content_based_model.fit(movies_df)

        self.ratings_df = ratings_df
        self.movies_df = movies_df
        self.is_fitted = True
        print("Hybrid model fitted successfully!")

    def get_user_recommendations(self, user_id, n_recommendations=10, method='hybrid'):
        """Get hybrid recommendations for a user"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        if method == 'collaborative':
            cf_recs = self.collaborative_model.get_user_recommendations(user_id, n_recommendations)
            return self._format_recommendations(cf_recs, 'collaborative')

        elif method == 'content_based':
            cb_recs = self.content_based_model.get_user_recommendations(
                user_id, self.ratings_df, n_recommendations
            )
            return self._format_recommendations(cb_recs, 'content_based')

        elif method == 'hybrid':
            return self._get_hybrid_recommendations(user_id, n_recommendations)

        else:
            raise ValueError("Method must be 'collaborative', 'content_based', or 'hybrid'")

    def _get_hybrid_recommendations(self, user_id, n_recommendations):
        """Generate hybrid recommendations by combining both approaches"""
        # Get recommendations from both models
        cf_recs = self.collaborative_model.get_user_recommendations(user_id, n_recommendations * 2)
        cb_recs = self.content_based_model.get_user_recommendations(
            user_id, self.ratings_df, n_recommendations * 2
        )

        # Convert to dictionaries for easier processing
        cf_dict = {}
        for rec in cf_recs:
            if isinstance(rec, tuple):
                movie_id, score = rec
                cf_dict[movie_id] = score
            elif isinstance(rec, dict):
                cf_dict[rec['movieId']] = rec.get('predicted_rating', rec.get('similarity_score', 1.0))

        cb_dict = {}
        for rec in cb_recs:
            if isinstance(rec, dict):
                cb_dict[rec['movieId']] = rec.get('similarity_score', rec.get('score', 1.0))

        # Combine scores
        all_movies = set(cf_dict.keys()) | set(cb_dict.keys())
        hybrid_scores = {}

        for movie_id in all_movies:
            cf_score = cf_dict.get(movie_id, 0)
            cb_score = cb_dict.get(movie_id, 0)

            # Normalize scores to 0-1 range
            cf_score_norm = min(cf_score / 5.0, 1.0) if cf_score > 0 else 0
            cb_score_norm = min(cb_score, 1.0) if cb_score > 0 else 0

            # Calculate weighted hybrid score
            hybrid_score = (self.cf_weight * cf_score_norm) + (self.cb_weight * cb_score_norm)

            if hybrid_score > 0:
                hybrid_scores[movie_id] = hybrid_score

        # Sort by hybrid score
        sorted_recommendations = sorted(
            hybrid_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:n_recommendations]

        # Format final recommendations
        final_recommendations = []
        for movie_id, hybrid_score in sorted_recommendations:
            movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
            if not movie_info.empty:
                movie = movie_info.iloc[0]
                final_recommendations.append({
                    'movieId': movie_id,
                    'title': movie['title'],
                    'genres': movie['genres'],
                    'hybrid_score': hybrid_score,
                    'cf_score': cf_dict.get(movie_id, 0),
                    'cb_score': cb_dict.get(movie_id, 0),
                    'method': 'hybrid'
                })

        return final_recommendations

    def _format_recommendations(self, recommendations, method):
        """Format recommendations with movie details"""
        formatted = []
        for rec in recommendations:
            if isinstance(rec, tuple):
                movie_id, score = rec
                movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
                if not movie_info.empty:
                    movie = movie_info.iloc[0]
                    formatted.append({
                        'movieId': movie_id,
                        'title': movie['title'],
                        'genres': movie['genres'],
                        'score': score,
                        'method': method
                    })
            elif isinstance(rec, dict):
                rec['method'] = method
                formatted.append(rec)

        return formatted

    def predict_rating(self, user_id, movie_id):
        """Predict rating using hybrid approach"""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        # Get predictions from both models
        cf_prediction = self.collaborative_model.predict_rating(user_id, movie_id)

        # For content-based, we need to simulate a rating prediction
        cb_recs = self.content_based_model.get_movie_recommendations(movie_id, 1)
        cb_prediction = None
        if cb_recs:
            # Use similarity score as a proxy for rating prediction
            cb_prediction = cb_recs[0].get('similarity_score', 0) * 5.0

        # Combine predictions
        if cf_prediction is not None and cb_prediction is not None:
            return (self.cf_weight * cf_prediction) + (self.cb_weight * cb_prediction)
        elif cf_prediction is not None:
            return cf_prediction
        elif cb_prediction is not None:
            return cb_prediction
        else:
            return None

    def get_model_performance(self, test_ratings):
        """Get performance comparison of different methods"""
        results = {}

        for method in ['collaborative', 'content_based', 'hybrid']:
            predictions = []
            actuals = []

            for _, rating in test_ratings.iterrows():
                predicted = self.predict_rating(rating['userId'], rating['movieId'])
                if predicted is not None:
                    predictions.append(predicted)
                    actuals.append(rating['rating'])

            if predictions:
                mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
                rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals))**2))
                results[method] = {'mae': mae, 'rmse': rmse, 'predictions': len(predictions)}

        return results