"""
Data preprocessing module for MovieLens dataset
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import re

class MovieLensPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.user_encoder = {}
        self.movie_encoder = {}
        self.genre_encoder = {}
    
    def clean_movie_data(self, movies_df):
        """Clean and preprocess movie data"""
        movies_clean = movies_df.copy()
        
        # Extract year from title
        movies_clean['year'] = movies_clean['title'].str.extract(r'\((\d{4})\)')
        movies_clean['year'] = pd.to_numeric(movies_clean['year'], errors='coerce')
        
        # Clean title (remove year)
        movies_clean['title_clean'] = movies_clean['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True)
        
        # Process genres
        movies_clean['genres_list'] = movies_clean['genres'].str.split('|')
        movies_clean['num_genres'] = movies_clean['genres_list'].str.len()
        
        # Create genre dummies
        genres_df = movies_clean['genres'].str.get_dummies(sep='|')
        movies_clean = pd.concat([movies_clean, genres_df], axis=1)
        
        return movies_clean
    
    def create_user_item_matrix(self, ratings_df, min_ratings=5):
        """Create user-item matrix for collaborative filtering"""
        # Filter users and movies with minimum ratings
        user_counts = ratings_df['userId'].value_counts()
        movie_counts = ratings_df['movieId'].value_counts()
        
        valid_users = user_counts[user_counts >= min_ratings].index
        valid_movies = movie_counts[movie_counts >= min_ratings].index
        
        filtered_ratings = ratings_df[
            (ratings_df['userId'].isin(valid_users)) & 
            (ratings_df['movieId'].isin(valid_movies))
        ]
        
        # Create pivot table
        user_item_matrix = filtered_ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating',
            fill_value=0
        )
        
        return user_item_matrix, filtered_ratings
    
    def prepare_content_features(self, movies_df, tags_df=None):
        """Prepare features for content-based filtering"""
        movies_processed = self.clean_movie_data(movies_df)
        
        # Combine textual features
        content_features = []
        
        # Add genres as text
        movies_processed['genres_text'] = movies_processed['genres'].str.replace('|', ' ')
        content_features.append('genres_text')
        
        # Add tags if available
        if tags_df is not None and len(tags_df) > 0:
            movie_tags = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x)).reset_index()
            movies_processed = movies_processed.merge(movie_tags, on='movieId', how='left')
            movies_processed['tag'] = movies_processed['tag'].fillna('')
            content_features.append('tag')
        
        # Combine all text features
        movies_processed['combined_features'] = movies_processed[content_features].apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )
        
        return movies_processed
    
    def split_data(self, ratings_df, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        # Group by user and split
        train_data = []
        test_data = []
        
        for user_id in ratings_df['userId'].unique():
            user_ratings = ratings_df[ratings_df['userId'] == user_id]
            
            if len(user_ratings) >= 5:  # Ensure minimum ratings per user
                train_user, test_user = train_test_split(
                    user_ratings, 
                    test_size=test_size, 
                    random_state=random_state
                )
                train_data.append(train_user)
                test_data.append(test_user)
            else:
                train_data.append(user_ratings)
        
        train_df = pd.concat(train_data, ignore_index=True) if train_data else pd.DataFrame()
        test_df = pd.concat(test_data, ignore_index=True) if test_data else pd.DataFrame()
        
        return train_df, test_df
    
    def get_popular_movies(self, ratings_df, movies_df, n_movies=50):
        """Get most popular movies for cold start problem"""
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        movie_stats.columns = ['movieId', 'avg_rating', 'rating_count']
        
        # Filter movies with minimum ratings and high average rating
        popular_movies = movie_stats[
            (movie_stats['rating_count'] >= 50) & 
            (movie_stats['avg_rating'] >= 3.5)
        ].sort_values(['avg_rating', 'rating_count'], ascending=False).head(n_movies)
        
        # Merge with movie details
        popular_movies = popular_movies.merge(movies_df[['movieId', 'title', 'genres']], on='movieId')
        
        return popular_movies
