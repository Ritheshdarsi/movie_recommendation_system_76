"""
Helper utilities for the recommendation system
"""
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import json

class RecommendationHelpers:
    @staticmethod
    def save_model(model, filepath):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {filepath}")

    @staticmethod
    def load_model(filepath):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded from {filepath}")
        return model

    @staticmethod
    def get_movie_details(movie_id, movies_df):
        """Get detailed information about a movie"""
        movie = movies_df[movies_df['movieId'] == movie_id]
        if movie.empty:
            return None

        movie_info = movie.iloc[0]
        details = {
            'movieId': movie_info['movieId'],
            'title': movie_info['title'],
            'genres': movie_info['genres'].split('|'),
            'year': movie_info.get('year', 'Unknown')
        }

        return details

    @staticmethod
    def format_recommendations(recommendations, movies_df):
        """Format recommendations with movie details"""
        formatted_recs = []

        for rec in recommendations:
            if isinstance(rec, tuple):
                movie_id, score = rec
                movie_details = RecommendationHelpers.get_movie_details(movie_id, movies_df)
                if movie_details:
                    movie_details['score'] = score
                    formatted_recs.append(movie_details)
            elif isinstance(rec, dict):
                formatted_recs.append(rec)

        return formatted_recs

    @staticmethod
    def get_user_profile(user_id, ratings_df, movies_df):
        """Get user's rating profile and preferences"""
        user_ratings = ratings_df[ratings_df['userId'] == user_id]

        if user_ratings.empty:
            return None

        # Merge with movie information
        user_profile = user_ratings.merge(movies_df, on='movieId', how='left')

        # Calculate statistics
        stats = {
            'user_id': user_id,
            'total_ratings': len(user_ratings),
            'avg_rating': user_ratings['rating'].mean(),
            'rating_std': user_ratings['rating'].std(),
            'min_rating': user_ratings['rating'].min(),
            'max_rating': user_ratings['rating'].max(),
            'favorite_movies': user_profile.nlargest(5, 'rating')[['title', 'rating', 'genres']].to_dict('records'),
            'least_favorite': user_profile.nsmallest(5, 'rating')[['title', 'rating', 'genres']].to_dict('records')
        }

        # Genre preferences
        genre_ratings = []
        for _, row in user_profile.iterrows():
            for genre in row['genres'].split('|'):
                genre_ratings.append({'genre': genre, 'rating': row['rating']})

        genre_df = pd.DataFrame(genre_ratings)
        genre_preferences = genre_df.groupby('genre')['rating'].agg(['mean', 'count']).reset_index()
        genre_preferences = genre_preferences[genre_preferences['count'] >= 2]  # At least 2 ratings

        stats['genre_preferences'] = genre_preferences.sort_values('mean', ascending=False).to_dict('records')

        return stats

    @staticmethod
    def create_diversity_metrics(recommendations, movies_df):
        """Calculate diversity metrics for recommendations"""
        if not recommendations:
            return {}

        # Extract movie IDs
        movie_ids = []
        for rec in recommendations:
            if isinstance(rec, dict):
                movie_ids.append(rec['movieId'])
            elif isinstance(rec, tuple):
                movie_ids.append(rec[0])

        # Get movie details
        rec_movies = movies_df[movies_df['movieId'].isin(movie_ids)]

        # Genre diversity
        all_genres = []
        for genres_str in rec_movies['genres']:
            all_genres.extend(genres_str.split('|'))

        unique_genres = len(set(all_genres))
        total_genre_occurrences = len(all_genres)
        genre_diversity = unique_genres / total_genre_occurrences if total_genre_occurrences > 0 else 0

        # Year diversity (if year information is available)
        year_diversity = 0
        if 'year' in rec_movies.columns:
            years = rec_movies['year'].dropna()
            if len(years) > 1:
                year_diversity = years.std() / years.mean() if years.mean() > 0 else 0

        return {
            'genre_diversity': genre_diversity,
            'unique_genres': unique_genres,
            'year_diversity': year_diversity,
            'total_recommendations': len(movie_ids)
        }

    @staticmethod
    def export_recommendations(recommendations, filepath, format='json'):
        """Export recommendations to file"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        if format.lower() == 'json':
            with open(filepath, 'w') as f:
                json.dump(recommendations, f, indent=2, default=str)
        elif format.lower() == 'csv':
            if isinstance(recommendations, list) and recommendations:
                df = pd.DataFrame(recommendations)
                df.to_csv(filepath, index=False)

        print(f"Recommendations exported to {filepath}")

    @staticmethod
    def calculate_popularity_bias(recommendations, ratings_df):
        """Calculate popularity bias in recommendations"""
        # Calculate movie popularity
        movie_popularity = ratings_df.groupby('movieId').size().reset_index(name='rating_count')
        popularity_percentile = movie_popularity['rating_count'].quantile(0.8)

        # Check recommendations
        popular_recs = 0
        total_recs = 0

        for rec_list in recommendations.values():
            for rec in rec_list:
                movie_id = rec['movieId'] if isinstance(rec, dict) else rec[0]
                movie_pop = movie_popularity[movie_popularity['movieId'] == movie_id]['rating_count']

                if not movie_pop.empty and movie_pop.iloc[0] >= popularity_percentile:
                    popular_recs += 1
                total_recs += 1

        popularity_bias = popular_recs / total_recs if total_recs > 0 else 0

        return {
            'popularity_bias': popularity_bias,
            'popular_recommendations': popular_recs,
            'total_recommendations': total_recs
        }

    @staticmethod
    def create_recommendation_explanation(user_id, movie_id, model_type, ratings_df, movies_df):
        """Create explanation for why a movie was recommended"""
        explanations = []

        if model_type == 'collaborative':
            # Find similar users who liked this movie
            movie_raters = ratings_df[
                (ratings_df['movieId'] == movie_id) & 
                (ratings_df['rating'] >= 4.0)
            ]['userId'].tolist()

            user_ratings = ratings_df[ratings_df['userId'] == user_id]
            similar_movies = []

            for other_user in movie_raters[:5]:
                other_ratings = ratings_df[
                    (ratings_df['userId'] == other_user) & 
                    (ratings_df['rating'] >= 4.0)
                ]
                common_movies = set(user_ratings['movieId']) & set(other_ratings['movieId'])
                if len(common_movies) >= 2:
                    similar_movies.extend(list(common_movies))

            if similar_movies:
                common_titles = movies_df[movies_df['movieId'].isin(similar_movies)]['title'].tolist()
                explanations.append(f"Users who liked {', '.join(common_titles[:3])} also enjoyed this movie")

        elif model_type == 'content_based':
            # Find movies with similar genres
            target_movie = movies_df[movies_df['movieId'] == movie_id]
            if not target_movie.empty:
                target_genres = set(target_movie.iloc[0]['genres'].split('|'))

                user_high_rated = ratings_df[
                    (ratings_df['userId'] == user_id) & 
                    (ratings_df['rating'] >= 4.0)
                ]

                similar_genre_movies = []
                for _, rating in user_high_rated.iterrows():
                    movie_info = movies_df[movies_df['movieId'] == rating['movieId']]
                    if not movie_info.empty:
                        movie_genres = set(movie_info.iloc[0]['genres'].split('|'))
                        if target_genres & movie_genres:
                            similar_genre_movies.append(movie_info.iloc[0]['title'])

                if similar_genre_movies:
                    common_genres = list(target_genres)
                    explanations.append(f"Recommended because you enjoyed {', '.join(similar_genre_movies[:2])} and this movie has similar genres: {', '.join(common_genres[:3])}")

        return explanations if explanations else ["Recommended based on your viewing history"]