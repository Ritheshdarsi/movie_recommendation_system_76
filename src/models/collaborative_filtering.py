"""
Collaborative Filtering implementation for Movie Recommendation System
"""
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')

class CollaborativeFiltering:
    def __init__(self, n_neighbors=20, metric='cosine', algorithm='brute'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.algorithm = algorithm
        self.model = None
        self.user_item_matrix = None
        self.user_similarity = None
        self.item_similarity = None
        
    def fit(self, user_item_matrix):
        """Fit collaborative filtering model"""
        self.user_item_matrix = user_item_matrix
        
        # Convert to sparse matrix for efficiency
        sparse_matrix = csr_matrix(user_item_matrix.values)
        
        # Fit KNN model for user-based CF
        self.model = NearestNeighbors(
            n_neighbors=min(self.n_neighbors, user_item_matrix.shape[0] - 1),
            metric=self.metric,
            algorithm=self.algorithm
        )
        self.model.fit(sparse_matrix)
        
        # Calculate user similarity matrix
        self.user_similarity = cosine_similarity(sparse_matrix)
        
        # Calculate item similarity matrix (transpose for item-based CF)
        self.item_similarity = cosine_similarity(sparse_matrix.T)
        
        print(f"Collaborative filtering model trained with {user_item_matrix.shape[0]} users and {user_item_matrix.shape[1]} items")
    
    def get_user_recommendations(self, user_id, n_recommendations=10, method='user_based'):
        """Get recommendations for a specific user"""
        if self.user_item_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if user_id not in self.user_item_matrix.index:
            return self._get_popular_recommendations(n_recommendations)
        
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        
        if method == 'user_based':
            return self._user_based_recommendations(user_idx, n_recommendations)
        elif method == 'item_based':
            return self._item_based_recommendations(user_idx, n_recommendations)
        else:
            raise ValueError("Method must be 'user_based' or 'item_based'")
    
    def _user_based_recommendations(self, user_idx, n_recommendations):
        """Generate user-based collaborative filtering recommendations"""
        user_vector = self.user_item_matrix.iloc[user_idx].values.reshape(1, -1)
        
        # Find similar users
        distances, indices = self.model.kneighbors(user_vector)
        similar_users = indices.flatten()[1:]  # Exclude the user itself
        
        # Get movies rated by similar users but not by target user
        user_ratings = self.user_item_matrix.iloc[user_idx]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        # Calculate predicted ratings
        recommendations = []
        for movie_id in unrated_movies:
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
            
            # Get ratings from similar users for this movie
            similar_user_ratings = []
            similarities = []
            
            for similar_user_idx in similar_users:
                if similar_user_idx < len(self.user_item_matrix):
                    rating = self.user_item_matrix.iloc[similar_user_idx, movie_idx]
                    if rating > 0:  # User has rated this movie
                        similar_user_ratings.append(rating)
                        similarities.append(self.user_similarity[user_idx, similar_user_idx])
            
            if similar_user_ratings and len(similarities) > 0:
                # Weighted average of similar users' ratings
                predicted_rating = np.average(similar_user_ratings, weights=similarities)
                recommendations.append((movie_id, predicted_rating))
        
        # Sort and return top recommendations
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]
    
    def _item_based_recommendations(self, user_idx, n_recommendations):
        """Generate item-based collaborative filtering recommendations"""
        user_ratings = self.user_item_matrix.iloc[user_idx]
        rated_movies = user_ratings[user_ratings > 0]
        unrated_movies = user_ratings[user_ratings == 0].index
        
        recommendations = []
        for movie_id in unrated_movies:
            movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
            
            # Find similar movies that user has rated
            predicted_rating = 0
            similarity_sum = 0
            
            for rated_movie_id, rating in rated_movies.items():
                rated_movie_idx = self.user_item_matrix.columns.get_loc(rated_movie_id)
                similarity = self.item_similarity[movie_idx, rated_movie_idx]
                
                if similarity > 0:
                    predicted_rating += similarity * rating
                    similarity_sum += similarity
            
            if similarity_sum > 0:
                predicted_rating /= similarity_sum
                recommendations.append((movie_id, predicted_rating))
        
        # Sort and return top recommendations
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]
    
    def _get_popular_recommendations(self, n_recommendations):
        """Get popular movies for cold start users"""
        if self.user_item_matrix is None:
            return []
        
        # Calculate movie popularity (mean rating * number of ratings)
        movie_scores = []
        for movie_id in self.user_item_matrix.columns:
            ratings = self.user_item_matrix[movie_id]
            rated_users = ratings[ratings > 0]
            
            if len(rated_users) >= 5:  # Minimum ratings threshold
                avg_rating = rated_users.mean()
                num_ratings = len(rated_users)
                popularity_score = avg_rating * np.log(num_ratings + 1)
                movie_scores.append((movie_id, popularity_score))
        
        movie_scores.sort(key=lambda x: x[1], reverse=True)
        return movie_scores[:n_recommendations]
    
    def predict_rating(self, user_id, movie_id, method='user_based'):
        """Predict rating for a specific user-movie pair"""
        if self.user_item_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if user_id not in self.user_item_matrix.index or movie_id not in self.user_item_matrix.columns:
            return None
        
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        movie_idx = self.user_item_matrix.columns.get_loc(movie_id)
        
        # If user has already rated the movie
        existing_rating = self.user_item_matrix.iloc[user_idx, movie_idx]
        if existing_rating > 0:
            return existing_rating
        
        if method == 'user_based':
            # Find similar users who rated this movie
            similar_users = []
            similarities = []
            
            for other_user_idx in range(len(self.user_item_matrix)):
                if other_user_idx != user_idx:
                    other_rating = self.user_item_matrix.iloc[other_user_idx, movie_idx]
                    if other_rating > 0:
                        similarity = self.user_similarity[user_idx, other_user_idx]
                        similar_users.append(other_rating)
                        similarities.append(similarity)
            
            if similar_users and len(similarities) > 0:
                return np.average(similar_users, weights=similarities)
        
        return None
