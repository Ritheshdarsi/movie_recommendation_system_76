"""
Visualization utilities for recommendation system analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

class RecommendationVisualizer:
    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
    def plot_rating_distribution(self, ratings_df, figsize=None):
        """Plot distribution of ratings and user activity"""
        if figsize is None:
            figsize = self.figsize
            
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('MovieLens Dataset Analysis', fontsize=16, fontweight='bold')
        
        # Rating distribution
        ratings_df['rating'].hist(bins=10, ax=axes[0,0], alpha=0.7, 
                                 edgecolor='black', color=self.colors[0])
        axes[0,0].set_title('Rating Distribution')
        axes[0,0].set_xlabel('Rating')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].grid(True, alpha=0.3)
        
        # Ratings per user
        user_rating_counts = ratings_df.groupby('userId').size()
        user_rating_counts.hist(bins=50, ax=axes[0,1], alpha=0.7, 
                               edgecolor='black', color=self.colors[1])
        axes[0,1].set_title('Ratings per User Distribution')
        axes[0,1].set_xlabel('Number of Ratings')
        axes[0,1].set_ylabel('Number of Users')
        axes[0,1].set_yscale('log')
        axes[0,1].grid(True, alpha=0.3)
        
        # Rating statistics
        rating_stats = ratings_df['rating'].describe()
        axes[1,0].barh(range(len(rating_stats)), rating_stats.values, 
                       color=self.colors[2], alpha=0.7)
        axes[1,0].set_yticks(range(len(rating_stats)))
        axes[1,0].set_yticklabels(rating_stats.index)
        axes[1,0].set_title('Rating Statistics')
        axes[1,0].set_xlabel('Value')
        
        # Timeline of ratings
        if 'timestamp' in ratings_df.columns:
            ratings_df['date'] = pd.to_datetime(ratings_df['timestamp'], unit='s')
            monthly_ratings = ratings_df.groupby(ratings_df['date'].dt.to_period('M')).size()
            monthly_ratings.plot(ax=axes[1,1], color=self.colors[3], alpha=0.8)
            axes[1,1].set_title('Ratings Timeline')
            axes[1,1].set_xlabel('Date')
            axes[1,1].set_ylabel('Number of Ratings')
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def plot_movie_popularity(self, ratings_df, movies_df, top_n=20, figsize=None):
        """Plot movie popularity analysis"""
        if figsize is None:
            figsize = self.figsize
            
        # Calculate movie statistics
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['count', 'mean', 'std']
        }).reset_index()
        
        movie_stats.columns = ['movieId', 'rating_count', 'avg_rating', 'rating_std']
        movie_stats = movie_stats.merge(movies_df[['movieId', 'title']], on='movieId')
        movie_stats['rating_std'] = movie_stats['rating_std'].fillna(0)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Movie Popularity Analysis', fontsize=16, fontweight='bold')
        
        # Most rated movies
        top_rated = movie_stats.nlargest(top_n, 'rating_count')
        axes[0,0].barh(range(len(top_rated)), top_rated['rating_count'], 
                       color=self.colors[0], alpha=0.7)
        axes[0,0].set_yticks(range(len(top_rated)))
        axes[0,0].set_yticklabels([title[:30] + '...' if len(title) > 30 else title 
                                  for title in top_rated['title']], fontsize=8)
        axes[0,0].set_xlabel('Number of Ratings')
        axes[0,0].set_title(f'Top {top_n} Most Rated Movies')
        axes[0,0].invert_yaxis()
        
        # Highest rated movies (with minimum ratings)
        min_ratings = 50
        top_avg = movie_stats[movie_stats['rating_count'] >= min_ratings].nlargest(top_n, 'avg_rating')
        axes[0,1].barh(range(len(top_avg)), top_avg['avg_rating'], 
                       color=self.colors[1], alpha=0.7)
        axes[0,1].set_yticks(range(len(top_avg)))
        axes[0,1].set_yticklabels([title[:30] + '...' if len(title) > 30 else title 
                                  for title in top_avg['title']], fontsize=8)
        axes[0,1].set_xlabel('Average Rating')
        axes[0,1].set_title(f'Top {top_n} Highest Rated Movies (≥{min_ratings} ratings)')
        axes[0,1].invert_yaxis()
        
        # Rating vs Popularity scatter
        sample_size = min(2000, len(movie_stats))
        sample_movies = movie_stats.sample(sample_size)
        scatter = axes[1,0].scatter(sample_movies['rating_count'], sample_movies['avg_rating'], 
                                   alpha=0.6, s=30, c=sample_movies['rating_std'], 
                                   cmap='viridis', edgecolors='black', linewidth=0.5)
        axes[1,0].set_xlabel('Number of Ratings (Log Scale)')
        axes[1,0].set_ylabel('Average Rating')
        axes[1,0].set_title('Movie Popularity vs Average Rating')
        axes[1,0].set_xscale('log')
        axes[1,0].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[1,0], label='Rating Std Dev')
        
        # Rating count distribution
        movie_stats['rating_count'].hist(bins=50, ax=axes[1,1], alpha=0.7, 
                                        edgecolor='black', color=self.colors[2])
        axes[1,1].set_xlabel('Number of Ratings')
        axes[1,1].set_ylabel('Number of Movies')
        axes[1,1].set_title('Distribution of Movie Rating Counts')
        axes[1,1].set_yscale('log')
        axes[1,1].set_xscale('log')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def plot_genre_analysis(self, movies_df, ratings_df=None, figsize=None):
        """Plot genre distribution and popularity"""
        if figsize is None:
            figsize = self.figsize
            
        # Extract all genres
        all_genres = []
        for genres in movies_df['genres']:
            if pd.notna(genres):
                all_genres.extend(genres.split('|'))
        
        genre_counts = Counter(all_genres)
        genre_df = pd.DataFrame(list(genre_counts.items()), columns=['Genre', 'Count'])
        genre_df = genre_df.sort_values('Count', ascending=True)
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle('Genre Analysis', fontsize=16, fontweight='bold')
        
        # Genre frequency
        axes[0].barh(genre_df['Genre'], genre_df['Count'], 
                     color=self.colors[0], alpha=0.7)
        axes[0].set_xlabel('Number of Movies')
        axes[0].set_title('Movies by Genre')
        axes[0].grid(True, alpha=0.3)
        
        # Genre ratings analysis (if ratings provided)
        if ratings_df is not None:
            genre_ratings = {}
            for _, movie in movies_df.iterrows():
                if pd.notna(movie['genres']):
                    movie_ratings = ratings_df[ratings_df['movieId'] == movie['movieId']]['rating']
                    if len(movie_ratings) > 0:
                        avg_rating = movie_ratings.mean()
                        for genre in movie['genres'].split('|'):
                            if genre not in genre_ratings:
                                genre_ratings[genre] = []
                            genre_ratings[genre].append(avg_rating)
            
            genre_avg_ratings = {genre: np.mean(ratings) for genre, ratings in genre_ratings.items()}
            genre_avg_df = pd.DataFrame(list(genre_avg_ratings.items()), 
                                       columns=['Genre', 'Avg_Rating'])
            genre_avg_df = genre_avg_df.sort_values('Avg_Rating', ascending=True)
            
            axes[1].barh(genre_avg_df['Genre'], genre_avg_df['Avg_Rating'], 
                        color=self.colors[1], alpha=0.7)
            axes[1].set_xlabel('Average Rating')
            axes[1].set_title('Average Rating by Genre')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def plot_user_behavior(self, ratings_df, figsize=None):
        """Plot user rating behavior analysis"""
        if figsize is None:
            figsize = self.figsize
            
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('User Behavior Analysis', fontsize=16, fontweight='bold')
        
        # User rating averages
        user_avg_ratings = ratings_df.groupby('userId')['rating'].mean()
        user_avg_ratings.hist(bins=30, ax=axes[0,0], alpha=0.7, 
                             edgecolor='black', color=self.colors[0])
        axes[0,0].set_xlabel('Average Rating Given')
        axes[0,0].set_ylabel('Number of Users')
        axes[0,0].set_title('Distribution of User Average Ratings')
        axes[0,0].grid(True, alpha=0.3)
        
        # User rating variance
        user_rating_std = ratings_df.groupby('userId')['rating'].std().fillna(0)
        user_rating_std.hist(bins=30, ax=axes[0,1], alpha=0.7, 
                            edgecolor='black', color=self.colors[1])
        axes[0,1].set_xlabel('Rating Standard Deviation')
        axes[0,1].set_ylabel('Number of Users')
        axes[0,1].set_title('User Rating Variance')
        axes[0,1].grid(True, alpha=0.3)
        
        # Rating activity over time (if timestamp available)
        if 'timestamp' in ratings_df.columns:
            ratings_df['hour'] = pd.to_datetime(ratings_df['timestamp'], unit='s').dt.hour
            hourly_ratings = ratings_df.groupby('hour').size()
            axes[1,0].bar(hourly_ratings.index, hourly_ratings.values, 
                         alpha=0.7, color=self.colors[2])
            axes[1,0].set_xlabel('Hour of Day')
            axes[1,0].set_ylabel('Number of Ratings')
            axes[1,0].set_title('Rating Activity by Hour')
            axes[1,0].grid(True, alpha=0.3)
        
        # User activity correlation
        user_stats = ratings_df.groupby('userId').agg({
            'rating': ['count', 'mean', 'std']
        }).reset_index()
        user_stats.columns = ['userId', 'rating_count', 'avg_rating', 'rating_std']
        user_stats['rating_std'] = user_stats['rating_std'].fillna(0)
        
        scatter = axes[1,1].scatter(user_stats['rating_count'], user_stats['avg_rating'],
                                   alpha=0.6, s=30, c=user_stats['rating_std'],
                                   cmap='plasma', edgecolors='black', linewidth=0.5)
        axes[1,1].set_xlabel('Number of Ratings Given')
        axes[1,1].set_ylabel('Average Rating Given')
        axes[1,1].set_title('User Activity vs Rating Behavior')
        axes[1,1].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[1,1], label='Rating Std Dev')
        
        plt.tight_layout()
        plt.show()
        
    def plot_model_comparison(self, results_dict, metric='rmse', figsize=None):
        """Plot comparison of different models"""
        if figsize is None:
            figsize = (10, 6)
            
        models = list(results_dict.keys())
        scores = [results_dict[model][metric] for model in models]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.bar(models, scores, alpha=0.7, color=self.colors[:len(models)])
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel(metric.upper())
        ax.set_title(f'Model Comparison - {metric.upper()}')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Rotate x-axis labels if needed
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()
        
    def plot_recommendation_analysis(self, recommendations, user_ratings=None, figsize=None):
        """Plot analysis of generated recommendations"""
        if figsize is None:
            figsize = self.figsize
            
        if not recommendations:
            print("No recommendations to analyze")
            return
            
        rec_df = pd.DataFrame(recommendations)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Recommendation Analysis', fontsize=16, fontweight='bold')
        
        # Score distribution
        if 'score' in rec_df.columns:
            rec_df['score'].hist(bins=15, ax=axes[0,0], alpha=0.7, 
                                edgecolor='black', color=self.colors[0])
            axes[0,0].set_xlabel('Recommendation Score')
            axes[0,0].set_ylabel('Frequency')
            axes[0,0].set_title('Score Distribution')
            axes[0,0].grid(True, alpha=0.3)
        
        # Genre distribution in recommendations
        if 'genres' in rec_df.columns:
            all_rec_genres = []
            for genres in rec_df['genres']:
                if pd.notna(genres):
                    all_rec_genres.extend(genres.split('|'))
            
            genre_counts = Counter(all_rec_genres)
            top_genres = dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:10])
            
            axes[0,1].bar(range(len(top_genres)), list(top_genres.values()), 
                         alpha=0.7, color=self.colors[1])
            axes[0,1].set_xticks(range(len(top_genres)))
            axes[0,1].set_xticklabels(list(top_genres.keys()), rotation=45, ha='right')
            axes[0,1].set_ylabel('Count')
            axes[0,1].set_title('Top Genres in Recommendations')
            axes[0,1].grid(True, alpha=0.3, axis='y')
        
        # Recommendation ranking
        if 'score' in rec_df.columns:
            axes[1,0].plot(range(1, len(rec_df) + 1), rec_df['score'].values, 
                          'o-', alpha=0.7, color=self.colors[2], linewidth=2, markersize=6)
            axes[1,0].set_xlabel('Recommendation Rank')
            axes[1,0].set_ylabel('Score')
            axes[1,0].set_title('Score vs Ranking')
            axes[1,0].grid(True, alpha=0.3)
        
        # Method comparison (if available)
        if 'method' in rec_df.columns:
            method_counts = rec_df['method'].value_counts()
            axes[1,1].pie(method_counts.values, labels=method_counts.index, 
                         autopct='%1.1f%%', colors=self.colors[:len(method_counts)])
            axes[1,1].set_title('Recommendation Methods Used')
        
        plt.tight_layout()
        plt.show()
