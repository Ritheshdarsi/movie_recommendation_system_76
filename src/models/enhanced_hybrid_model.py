"""
Enhanced Hybrid Recommendation System with Genre and Language Filtering
"""
import pandas as pd
import numpy as np
from .hybrid_model import HybridRecommendationSystem
import re

class EnhancedHybridRecommendationSystem(HybridRecommendationSystem):
    def __init__(self, cf_weight=0.4, cb_weight=0.3, genre_weight=0.2, language_weight=0.1):
        super().__init__(cf_weight, cb_weight)
        self.genre_weight = genre_weight
        self.language_weight = language_weight
        self.language_patterns = {
            'hindi': r'(hindi|bollywood|indian)',
            'spanish': r'(spanish|español|mexico|argentina)',
            'french': r'(french|français|france)',
            'german': r'(german|deutsch|germany)',
            'italian': r'(italian|italiano|italy)',
            'japanese': r'(japanese|japan|anime)',
            'korean': r'(korean|korea|k-)',
            'chinese': r'(chinese|china|mandarin|cantonese)',
            'english': r'(american|british|english|usa|uk)'
        }
    
    def get_enhanced_recommendations(self, user_id, preferred_genres=None, preferred_language=None, 
                                   n_recommendations=10, method='hybrid'):
        """Get recommendations with genre and language filtering"""
        
        # Get base recommendations
        base_recommendations = self.get_user_recommendations(
            user_id, n_recommendations=n_recommendations * 3, method=method
        )
        
        if not base_recommendations:
            return self._get_fallback_recommendations(preferred_genres, preferred_language, n_recommendations)
        
        # Apply genre and language filtering/boosting
        enhanced_recs = []
        
        for rec in base_recommendations:
            if isinstance(rec, dict):
                enhanced_score = self._calculate_enhanced_score(
                    rec, preferred_genres, preferred_language
                )
                rec['enhanced_score'] = enhanced_score
                enhanced_recs.append(rec)
            elif isinstance(rec, tuple):
                movie_id, score = rec[0], rec[1]
                movie_info = self.movies_df[self.movies_df['movieId'] == movie_id]
                if not movie_info.empty:
                    movie = movie_info.iloc[0]
                    rec_dict = {
                        'movieId': movie_id,
                        'title': movie['title'],
                        'genres': movie['genres'],
                        'score': score,
                        'method': method
                    }
                    enhanced_score = self._calculate_enhanced_score(
                        rec_dict, preferred_genres, preferred_language
                    )
                    rec_dict['enhanced_score'] = enhanced_score
                    enhanced_recs.append(rec_dict)
        
        # Sort by enhanced score
        enhanced_recs.sort(key=lambda x: x.get('enhanced_score', 0), reverse=True)
        
        # Apply strict filtering if preferences are specified
        if preferred_genres or preferred_language != 'any':
            filtered_recs = self._apply_strict_filtering(
                enhanced_recs, preferred_genres, preferred_language
            )
            if len(filtered_recs) >= n_recommendations:
                enhanced_recs = filtered_recs
        
        return enhanced_recs[:n_recommendations]
    
    def _calculate_enhanced_score(self, rec, preferred_genres, preferred_language):
        """Calculate enhanced score including genre and language preferences"""
        base_score = rec.get('hybrid_score', rec.get('score', 0))
        
        # Genre boost
        genre_boost = 0
        if preferred_genres:
            movie_genres = rec.get('genres', '').split('|')
            genre_matches = len([g for g in preferred_genres if g in movie_genres])
            genre_boost = (genre_matches / len(preferred_genres)) * self.genre_weight
        
        # Language boost
        language_boost = 0
        if preferred_language and preferred_language != 'any':
            language_boost = self._calculate_language_boost(rec, preferred_language)
        
        # Year boost (newer movies get slight boost)
        year_boost = self._calculate_year_boost(rec)
        
        enhanced_score = base_score + genre_boost + language_boost + year_boost
        return min(enhanced_score, 5.0)  # Cap at 5.0
    
    def _calculate_language_boost(self, rec, preferred_language):
        """Calculate language preference boost"""
        title = rec.get('title', '').lower()
        
        if preferred_language in self.language_patterns:
            pattern = self.language_patterns[preferred_language]
            if re.search(pattern, title, re.IGNORECASE):
                return self.language_weight
        
        return 0
    
    def _calculate_year_boost(self, rec):
        """Give slight boost to newer movies"""
        title = rec.get('title', '')
        year_match = re.search(r'\((\d{4})\)', title)
        
        if year_match:
            year = int(year_match.group(1))
            if year >= 2010:
                return 0.1
            elif year >= 2000:
                return 0.05
        
        return 0
    
    def _apply_strict_filtering(self, recommendations, preferred_genres, preferred_language):
        """Apply strict filtering based on preferences"""
        filtered = []
        
        for rec in recommendations:
            # Genre filtering
            if preferred_genres:
                movie_genres = rec.get('genres', '').split('|')
                if not any(genre in movie_genres for genre in preferred_genres):
                    continue
            
            # Language filtering
            if preferred_language and preferred_language != 'any':
                if not self._matches_language(rec, preferred_language):
                    continue
            
            filtered.append(rec)
        
        return filtered
    
    def _matches_language(self, rec, preferred_language):
        """Check if movie matches preferred language"""
        title = rec.get('title', '').lower()
        
        if preferred_language in self.language_patterns:
            pattern = self.language_patterns[preferred_language]
            return bool(re.search(pattern, title, re.IGNORECASE))
        
        return True
    
    def _get_fallback_recommendations(self, preferred_genres, preferred_language, n_recommendations):
        """Get fallback recommendations based on preferences"""
        if not hasattr(self, 'movies_df') or self.movies_df is None:
            return []
        
        # Filter movies by preferences
        filtered_movies = self.movies_df.copy()
        
        if preferred_genres:
            genre_mask = filtered_movies['genres'].apply(
                lambda x: any(genre in str(x).split('|') for genre in preferred_genres)
            )
            filtered_movies = filtered_movies[genre_mask]
        
        if preferred_language and preferred_language != 'any':
            language_mask = filtered_movies['title'].apply(
                lambda x: self._matches_language({'title': x}, preferred_language)
            )
            filtered_movies = filtered_movies[language_mask]
        
        # Return top movies (can be enhanced with ratings data)
        recommendations = []
        for _, movie in filtered_movies.head(n_recommendations).iterrows():
            recommendations.append({
                'movieId': movie['movieId'],
                'title': movie['title'],
                'genres': movie['genres'],
                'enhanced_score': 3.5,  # Default score
                'method': 'fallback'
            })
        
        return recommendations
    
    def get_genre_based_recommendations(self, preferred_genres, n_recommendations=10):
        """Get recommendations based purely on genre preferences"""
        if not hasattr(self, 'movies_df') or self.movies_df is None:
            return []
        
        if not preferred_genres:
            return []
        
        # Score movies based on genre matches
        genre_scores = []
        for _, movie in self.movies_df.iterrows():
            movie_genres = str(movie['genres']).split('|')
            genre_matches = len([g for g in preferred_genres if g in movie_genres])
            
            if genre_matches > 0:
                score = genre_matches / len(preferred_genres)
                genre_scores.append({
                    'movieId': movie['movieId'],
                    'title': movie['title'],
                    'genres': movie['genres'],
                    'genre_score': score,
                    'method': 'genre_based'
                })
        
        # Sort by genre score
        genre_scores.sort(key=lambda x: x['genre_score'], reverse=True)
        
        return genre_scores[:n_recommendations]
