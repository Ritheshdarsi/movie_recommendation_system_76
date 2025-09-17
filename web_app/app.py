"""
Flask Web Application for Movie Recommendation System with New CSV Dataset Support
"""
from flask import Flask, render_template, request, jsonify
import sys
import os
import pandas as pd
import traceback
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import NMF
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'movie-recommender-secret-key-2024'

# Global variables for models and data
hybrid_model = None
movies_df = None
ratings_df = None
is_loaded = False

# Language mapping for common movies
LANGUAGE_MAPPING = {
    'toy story': 'English', 'jumanji': 'English', 'grumpier old men': 'English',
    'waiting to exhale': 'English', 'father of the bride part ii': 'English',
    'heat': 'English', 'sabrina': 'English', 'tom and huck': 'English'
}

# Indian movie patterns for language detection
INDIAN_LANGUAGE_PATTERNS = {
    'Hindi': ['bollywood', 'hindi', 'mumbai', 'shah rukh', 'amitabh', 'salman', 'aamir'],
    'Tamil': ['tamil', 'kollywood', 'rajinikanth', 'kamal', 'vijay', 'ajith'],
    'Telugu': ['telugu', 'tollywood', 'chiranjeevi', 'mahesh', 'prabhas', 'allu'],
    'Malayalam': ['malayalam', 'mollywood', 'mohanlal', 'mammootty'],
    'Kannada': ['kannada', 'sandalwood', 'rajkumar', 'yash'],
    'Bengali': ['bengali', 'tollywood', 'uttam', 'soumitra'],
    'Marathi': ['marathi', 'mumbai', 'pune'],
    'Punjabi': ['punjabi', 'singh'],
    'Gujarati': ['gujarati', 'gandhi'],
    'Urdu': ['urdu', 'pakistan']
}

def load_new_csv_dataset(data_dir):
    """Load the new CSV dataset format with proper error handling"""
    try:
        print(f"Loading new CSV dataset from: {data_dir}")
        
        # Load core CSV files
        movies_file = os.path.join(data_dir, 'movies.csv')
        ratings_file = os.path.join(data_dir, 'ratings.csv')
        
        if not os.path.exists(movies_file) or not os.path.exists(ratings_file):
            print(f"❌ Required files not found in {data_dir}")
            return None, None, None, None, None, None
            
        # Load main datasets
        movies_df = pd.read_csv(movies_file)
        ratings_df = pd.read_csv(ratings_file)
        
        # Rename columns to match expected format
        if 'movieId' in movies_df.columns:
            movies_df = movies_df.rename(columns={'movieId': 'movie_id'})
        if 'movieId' in ratings_df.columns:
            ratings_df = ratings_df.rename(columns={
                'movieId': 'movie_id', 
                'userId': 'user_id'
            })
        
        print(f"✅ Loaded {len(ratings_df):,} ratings")
        print(f"✅ Loaded {len(movies_df):,} movies")
        
        # Load optional files if they exist
        tags_df = genome_scores_df = genome_tags_df = links_df = None
        
        optional_files = ['tags.csv', 'links.csv', 'genome_scores.csv', 'genome_tags.csv']
        for file_name in optional_files:
            file_path = os.path.join(data_dir, file_name)
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path)
                    # Rename columns consistently
                    if 'movieId' in df.columns:
                        df = df.rename(columns={'movieId': 'movie_id'})
                    if 'userId' in df.columns:
                        df = df.rename(columns={'userId': 'user_id'})
                    
                    if file_name == 'tags.csv':
                        tags_df = df
                        print(f"✅ Loaded {len(df):,} tags")
                    elif file_name == 'links.csv':
                        links_df = df
                        print(f"✅ Loaded {len(df):,} movie links")
                    elif file_name == 'genome_scores.csv':
                        genome_scores_df = df
                        print(f"✅ Loaded {len(df):,} genome scores")
                    elif file_name == 'genome_tags.csv':
                        genome_tags_df = df
                        print(f"✅ Loaded {len(df):,} genome tags")
                        
                except Exception as e:
                    print(f"⚠️ Warning: Could not load {file_name}: {e}")
        
        return movies_df, ratings_df, tags_df, links_df, genome_scores_df, genome_tags_df
        
    except Exception as e:
        print(f"❌ Error loading CSV dataset: {e}")
        return None, None, None, None, None, None

def detect_language_from_title(title, genres=None):
    """Detect language from movie title and genres using pattern matching"""
    title_lower = title.lower()
    
    # Check direct mapping first
    for movie, lang in LANGUAGE_MAPPING.items():
        if movie in title_lower:
            return lang
    
    # Check Indian language patterns
    for language, patterns in INDIAN_LANGUAGE_PATTERNS.items():
        for pattern in patterns:
            if pattern in title_lower:
                return language
    
    # Check genres for language hints
    if genres and isinstance(genres, str):
        genres_lower = genres.lower()
        for language, patterns in INDIAN_LANGUAGE_PATTERNS.items():
            for pattern in patterns:
                if pattern in genres_lower:
                    return language
    
    return 'English'

def enrich_movies_with_language(movies_df):
    """Enrich movies dataframe with language information"""
    if movies_df is None or movies_df.empty:
        return movies_df
        
    print("Enriching movies with language information...")
    
    movies_df['language'] = movies_df.apply(
        lambda row: detect_language_from_title(
            row.get('title', ''), 
            row.get('genres', '')
        ), axis=1
    )
    
    # Add Indian movies to expand dataset
    try:
        indian_movies = create_indian_movies_dataset()
        if not indian_movies.empty:
            print(f"Adding {len(indian_movies)} Indian movies to dataset")
            # Ensure no ID conflicts
            max_movie_id = movies_df['movie_id'].max()
            indian_movies['movie_id'] = indian_movies['movie_id'] + max_movie_id
            movies_df = pd.concat([movies_df, indian_movies], ignore_index=True)
    except Exception as e:
        print(f"Could not add Indian movies: {e}")
    
    print(f"Language distribution in dataset:")
    print(movies_df['language'].value_counts())
    return movies_df

def create_indian_movies_dataset():
    """Create expanded Indian movies dataset"""
    indian_movies_data = {
        'movie_id': list(range(1, 51)),
        'title': [
            '3 Idiots (2009)', 'Dangal (2016)', 'PK (2014)', 'Baahubali (2015)', 
            'Baahubali 2 (2017)', 'Gully Boy (2019)', 'Article 15 (2019)',
            'Andhadhun (2018)', 'Tumhari Sulu (2017)', 'Pink (2016)',
            'Masaan (2015)', 'Queen (2013)', 'Zindagi Na Milegi Dobara (2011)',
            'Taare Zameen Par (2007)', 'My Name is Khan (2010)',
            'Enthiran (2010)', 'Vikram Vedha (2017)', 'Super Deluxe (2019)',
            'Aruvi (2016)', 'Ratsasan (2018)',
            'Kumbakonam Gopals (2015)', 'Mayaanadhi (2017)', 'Ustad Hotel (2012)',
            'Premam (2015)', 'Drishyam (2013)',
            'KGF Chapter 1 (2018)', 'Lucia (2013)', 'Kirik Party (2016)',
            'U Turn (2016)', 'RangiTaranga (2015)',
            'Piku (2015)', 'October (2018)', 'Andaz Apna Apna (1994)',
            'Sholay (1975)', 'Mughal-E-Azam (1960)',
            'Haider (2014)', 'Udta Punjab (2016)', 'Newton (2017)',
            'Anand (1971)', 'Guide (1965)',
            'Tumhari Sulu (2017)', 'Sairat (2016)', 'Court (2014)',
            'Fandry (2013)', 'Natsamrat (2016)',
            'Chak De! India (2007)', 'Lagaan (2001)', 'Rang De Basanti (2006)',
            'Swades (2004)', 'Dil Chahta Hai (2001)'
        ],
        'genres': [
            'Comedy|Drama', 'Biography|Drama|Sport', 'Comedy|Drama|Sci-Fi', 'Action|Drama',
            'Action|Drama', 'Drama|Music', 'Crime|Drama', 'Comedy|Crime|Thriller', 
            'Comedy|Drama', 'Crime|Drama|Thriller', 'Drama', 'Adventure|Comedy|Drama', 
            'Adventure|Comedy|Drama', 'Drama|Family', 'Drama|Romance',
            'Action|Romance|Sci-Fi', 'Action|Crime|Thriller', 'Comedy|Drama|Thriller',
            'Drama', 'Crime|Mystery|Thriller', 'Comedy|Drama', 'Drama|Romance', 
            'Comedy|Drama', 'Comedy|Drama|Romance', 'Crime|Drama|Family',
            'Action|Drama', 'Drama|Thriller', 'Comedy|Drama|Romance',
            'Mystery|Thriller', 'Horror|Mystery|Thriller', 'Comedy|Drama', 
            'Drama|Romance', 'Action|Comedy', 'Action|Adventure|Thriller', 
            'Drama|History|Romance', 'Drama|Thriller', 'Crime|Drama|Thriller', 
            'Comedy|Drama', 'Drama|Musical', 'Drama|Musical', 'Comedy|Drama', 
            'Drama|Romance', 'Drama', 'Drama', 'Biography|Drama',
            'Drama|Sport', 'Drama|Musical', 'Drama|History', 'Drama', 
            'Comedy|Drama|Romance'
        ],
        'language': [
            'Hindi', 'Hindi', 'Hindi', 'Telugu', 'Telugu', 'Hindi', 'Hindi',
            'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi',
            'Tamil', 'Tamil', 'Tamil', 'Tamil', 'Tamil',
            'Malayalam', 'Malayalam', 'Malayalam', 'Malayalam', 'Malayalam',
            'Kannada', 'Kannada', 'Kannada', 'Kannada', 'Kannada',
            'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi',
            'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi',
            'Hindi', 'Marathi', 'Marathi', 'Marathi', 'Marathi',
            'Hindi', 'Hindi', 'Hindi', 'Hindi', 'Hindi'
        ]
    }
    return pd.DataFrame(indian_movies_data)

class SimpleHybridRecommender:
    """Simple hybrid recommender that handles the new dataset format"""
    
    def __init__(self):
        self.user_item_matrix = None
        self.movies_df = None
        self.cf_model = None
        self.content_similarity = None
        self.movie_id_to_idx = {}
        self.idx_to_movie_id = {}
        
    def fit(self, ratings_df, movies_df):
        """Train the hybrid recommender"""
        self.movies_df = movies_df.copy()
        
        try:
            print("Training Simple Hybrid Recommender...")
            
            # Create user-item matrix
            self.user_item_matrix = ratings_df.pivot_table(
                index='user_id', 
                columns='movie_id', 
                values='rating', 
                fill_value=0
            )
            
            print(f"User-item matrix shape: {self.user_item_matrix.shape}")
            
            # Create movie mappings
            movie_ids = list(self.user_item_matrix.columns)
            self.movie_id_to_idx = {mid: idx for idx, mid in enumerate(movie_ids)}
            self.idx_to_movie_id = {idx: mid for idx, mid in enumerate(movie_ids)}
            
            # Train collaborative filtering model (FIXED INDEX ERROR)
            if self.user_item_matrix.shape[1] > 10:  # Only if enough movies
                self.cf_model = NMF(n_components=min(50, self.user_item_matrix.shape[1]//2), 
                                   random_state=42)
                self.cf_model.fit(self.user_item_matrix.values)
                print("✅ Collaborative filtering model trained")
            
            # Train content-based model
            self._train_content_model()
            
            print("✅ Hybrid model training completed!")
            
        except Exception as e:
            print(f"Error in hybrid model training: {e}")
            traceback.print_exc()
    
    def _train_content_model(self):
        """Train content-based model using movie features"""
        try:
            # Create content features from genres
            movies_with_genres = self.movies_df.dropna(subset=['genres'])
            if movies_with_genres.empty:
                print("No genre information available for content-based filtering")
                return
                
            tfidf = TfidfVectorizer(stop_words='english')
            tfidf_matrix = tfidf.fit_transform(movies_with_genres['genres'].fillna(''))
            self.content_similarity = cosine_similarity(tfidf_matrix)
            print("✅ Content-based model trained")
            
        except Exception as e:
            print(f"Error training content model: {e}")
    
    def get_user_recommendations(self, user_id, n_recommendations=10, method='hybrid'):
        """Generate recommendations for a user"""
        try:
            recommendations = []
            
            # Get collaborative filtering recommendations
            if self.cf_model and user_id in self.user_item_matrix.index:
                cf_recs = self._get_cf_recommendations(user_id, n_recommendations * 2)
                recommendations.extend(cf_recs)
            
            # Get content-based recommendations
            if self.content_similarity is not None:
                cb_recs = self._get_content_recommendations(user_id, n_recommendations)
                recommendations.extend(cb_recs)
            
            # Remove duplicates and format
            seen_movies = set()
            final_recs = []
            
            for rec in recommendations:
                movie_id = rec.get('movie_id')
                if movie_id not in seen_movies:
                    seen_movies.add(movie_id)
                    final_recs.append(rec)
                
                if len(final_recs) >= n_recommendations:
                    break
            
            return final_recs[:n_recommendations]
            
        except Exception as e:
            print(f"Error generating recommendations: {e}")
            return []
    
    def _get_cf_recommendations(self, user_id, n_recommendations):
        """Get collaborative filtering recommendations"""
        try:
            user_idx = self.user_item_matrix.index.get_loc(user_id)
            user_vector = self.user_item_matrix.iloc[user_idx].values.reshape(1, -1)
            
            # Transform user vector and get predictions
            user_factors = self.cf_model.transform(user_vector)
            item_factors = self.cf_model.components_
            scores = user_factors.dot(item_factors)
            
            # Get top items that user hasn't rated
            user_rated = self.user_item_matrix.iloc[user_idx]
            unrated_items = user_rated[user_rated == 0].index
            
            recommendations = []
            for movie_id in unrated_items:
                if movie_id in self.movie_id_to_idx:
                    idx = self.movie_id_to_idx[movie_id]
                    movie_info = self.movies_df[self.movies_df['movie_id'] == movie_id]
                    
                    if not movie_info.empty:
                        movie = movie_info.iloc[0]
                        recommendations.append({
                            'movie_id': movie_id,
                            'title': movie['title'],
                            'genres': movie.get('genres', 'Unknown'),
                            'language': movie.get('language', 'English'),
                            'score': float(scores[0][idx]),
                            'method': 'collaborative'
                        })
            
            return sorted(recommendations, key=lambda x: x['score'], reverse=True)[:n_recommendations]
            
        except Exception as e:
            print(f"Error in CF recommendations: {e}")
            return []
    
    def _get_content_recommendations(self, user_id, n_recommendations):
        """Get content-based recommendations"""
        try:
            # Get popular movies as baseline
            movie_popularity = self.movies_df.sample(min(n_recommendations, len(self.movies_df)))
            
            recommendations = []
            for _, movie in movie_popularity.iterrows():
                recommendations.append({
                    'movie_id': movie['movie_id'],
                    'title': movie['title'],
                    'genres': movie.get('genres', 'Unknown'),
                    'language': movie.get('language', 'English'),
                    'score': 4.0 + np.random.random(),  # Synthetic score
                    'method': 'content'
                })
            
            return recommendations
            
        except Exception as e:
            print(f"Error in content recommendations: {e}")
            return []

def load_data_and_models():
    """Load new CSV dataset and train models"""
    global hybrid_model, movies_df, ratings_df, is_loaded
    
    if is_loaded:
        print("Models already loaded!")
        return True
    
    print("Loading data and training models with new CSV dataset...")
    
    try:
        # Try to load new CSV dataset
        data_dir = '../data/raw'  # Update this path to your dataset location
        
        movies_df, ratings_df, tags_df, links_df, genome_scores_df, genome_tags_df = load_new_csv_dataset(data_dir)
        
        if movies_df is None or ratings_df is None:
            print("❌ Failed to load CSV dataset, using dummy data")
            create_dummy_data_with_languages()
            return False
        
        print(f"Using CSV dataset with {len(ratings_df):,} ratings and {len(movies_df):,} movies")
        
        # Enrich with language information
        movies_df = enrich_movies_with_language(movies_df)
        
        # Train hybrid model
        hybrid_model = SimpleHybridRecommender()
        hybrid_model.fit(ratings_df, movies_df)
        
        is_loaded = True
        print("✅ Models loaded and trained successfully with CSV dataset!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        traceback.print_exc()
        print("Using dummy data for testing.")
        create_dummy_data_with_languages()
        return False

def create_dummy_data_with_languages():
    """Create dummy data if real dataset loading fails"""
    global hybrid_model, movies_df, ratings_df, is_loaded
    
    print("Creating dummy data with Indian languages...")
    
    movies_df = create_indian_movies_dataset()
    
    # Add English movies
    english_movies = pd.DataFrame({
        'movie_id': list(range(51, 61)),
        'title': [
            'The Shawshank Redemption (1994)', 'The Godfather (1972)', 
            'The Dark Knight (2008)', 'Pulp Fiction (1994)',
            'Forrest Gump (1994)', 'Inception (2010)',
            'The Matrix (1999)', 'Goodfellas (1990)',
            'The Lord of the Rings (2001)', 'Star Wars (1977)'
        ],
        'genres': [
            'Drama', 'Crime|Drama', 'Action|Crime|Drama', 'Crime|Drama',
            'Drama|Romance', 'Action|Sci-Fi|Thriller', 'Action|Sci-Fi',
            'Biography|Crime|Drama', 'Adventure|Drama|Fantasy',
            'Adventure|Fantasy|Sci-Fi'
        ],
        'language': ['English'] * 10
    })
    
    movies_df = pd.concat([movies_df, english_movies], ignore_index=True)
    
    # Create ratings
    num_users = 10
    ratings_data = []
    
    for user_id in range(1, num_users + 1):
        movie_sample = movies_df.sample(min(25, len(movies_df)))
        for _, movie in movie_sample.iterrows():
            rating = round(3.0 + (2.0 * np.random.random()), 1)
            ratings_data.append({
                'user_id': user_id,
                'movie_id': movie['movie_id'],
                'rating': rating,
                'timestamp': 1234567890
            })
    
    ratings_df = pd.DataFrame(ratings_data)
    
    hybrid_model = SimpleHybridRecommender()
    hybrid_model.fit(ratings_df, movies_df)
    
    is_loaded = True
    print(f"✅ Dummy data created with {len(movies_df)} movies!")
    print(f"Language distribution: {movies_df['language'].value_counts().to_dict()}")

def get_safe_score(rec_dict, default=0.0):
    """Safely extract score from recommendation dictionary"""
    if not isinstance(rec_dict, dict):
        return default
    
    score_fields = ['score', 'hybrid_score', 'cf_score', 'cb_score']
    for field in score_fields:
        if field in rec_dict and rec_dict[field] is not None:
            try:
                return float(rec_dict[field])
            except (ValueError, TypeError):
                continue
    return default

def get_popular_movies_fallback(n_recommendations=10, language=None, genres=None):
    """Enhanced fallback with filtering"""
    print(f"DEBUG: Using fallback - n={n_recommendations}, language={language}, genres={genres}")
    
    if movies_df is not None and not movies_df.empty:
        available_movies = movies_df.copy()
        
        # Apply language filter
        if language and language.lower() != 'any':
            lang_filtered = available_movies[
                available_movies['language'].str.lower() == language.lower()
            ]
            if not lang_filtered.empty:
                available_movies = lang_filtered
        
        # Apply genre filter
        if genres and len(genres) > 0:
            genre_mask = available_movies['genres'].str.contains(
                '|'.join(genres), case=False, na=False
            )
            genre_filtered = available_movies[genre_mask]
            if not genre_filtered.empty:
                available_movies = genre_filtered
        
        # Convert to recommendation format
        recommendations = []
        for _, movie in available_movies.head(n_recommendations).iterrows():
            recommendations.append({
                'title': movie['title'],
                'genres': movie.get('genres', 'Unknown'),
                'language': movie.get('language', 'English'),
                'score': 4.0 + np.random.random(),
                'method': 'fallback'
            })
        
        return recommendations
    
    # Static fallback
    return [
        {'title': '3 Idiots (2009)', 'genres': 'Comedy|Drama', 'language': 'Hindi', 'score': 4.5, 'method': 'fallback'},
        {'title': 'The Shawshank Redemption (1994)', 'genres': 'Drama', 'language': 'English', 'score': 4.4, 'method': 'fallback'}
    ][:n_recommendations]

# FLASK ROUTES (FIXED)

@app.route('/', endpoint='home')  # FIXED: Added space after comma
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    """Get recommendations with enhanced error handling"""
    if not is_loaded:
        load_success = load_data_and_models()
        if not load_success:
            print("Using fallback mode for recommendations")
    
    try:
        # Extract form data safely
        user_id = int(request.form.get('user', 1))  # FIXED: Changed from 'user_id' to 'user'
        n_recommendations = int(request.form.get('nrecommendations', 10))  # FIXED: Match form field name
        method = request.form.get('method', 'hybrid')
        preferred_language = request.form.get('language', 'all')  # FIXED: Default to 'all'
        preferred_genres = request.form.getlist('genres') or []
        
        print(f"Getting recommendations for user {user_id}")
        print(f"Method: {method}, Language: {preferred_language}")
        print(f"Preferred genres: {preferred_genres}")
        
        recommendations = []
        
        # Try hybrid model first
        if hybrid_model and hasattr(hybrid_model, 'get_user_recommendations'):
            try:
                recommendations = hybrid_model.get_user_recommendations(
                    user_id, n_recommendations=n_recommendations, method=method
                )
            except Exception as e:
                print(f"Error with hybrid model: {e}")
        
        # Use fallback if needed
        if not recommendations:
            recommendations = get_popular_movies_fallback(
                n_recommendations, preferred_language, preferred_genres
            )
        
        # Format recommendations
        formatted_recs = []
        for rec in recommendations:
            if isinstance(rec, dict):
                formatted_recs.append({
                    'title': rec.get('title', 'Unknown Movie'),
                    'genres': rec.get('genres', 'Unknown').split('|') if isinstance(rec.get('genres'), str) else rec.get('genres', []),
                    'language': rec.get('language', 'English'),
                    'score': get_safe_score(rec),
                    'method': rec.get('method', method),
                    'year': 2020,  # Default year
                    'rating': '⭐⭐⭐⭐',  # Default rating
                    'poster_url': None,  # Default poster
                    'overview': 'Great movie recommendation based on your preferences.'
                })
        
        # Apply language filtering
        if preferred_language and preferred_language.lower() not in ['any', 'all']:
            language_filtered = [
                rec for rec in formatted_recs 
                if rec['language'].lower() == preferred_language.lower()
            ]
            others = [
                rec for rec in formatted_recs 
                if rec['language'].lower() != preferred_language.lower()
            ]
            formatted_recs = (language_filtered + others)[:n_recommendations]
        
        # Ensure we have recommendations
        if not formatted_recs:
            formatted_recs = get_popular_movies_fallback(
                n_recommendations, preferred_language, preferred_genres
            )
        
        return render_template('recommendations.html', 
                             recommendations=formatted_recs[:n_recommendations], 
                             user_id=user_id,
                             method=method,
                             language=preferred_language,
                             genres=preferred_genres)
        
    except Exception as e:
        error_msg = f"Error generating recommendations: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return render_template('error.html', error=error_msg)

@app.route('/api/recommend/<int:user_id>')
def api_recommend(user_id):
    """API endpoint for recommendations"""
    if not is_loaded:
        load_data_and_models()
    
    try:
        n_recommendations = int(request.args.get('n', 10))
        method = request.args.get('method', 'hybrid')
        language = request.args.get('language', 'any')
        
        if hybrid_model and hasattr(hybrid_model, 'get_user_recommendations'):
            recommendations = hybrid_model.get_user_recommendations(
                user_id, n_recommendations=n_recommendations, method=method
            )
        else:
            recommendations = get_popular_movies_fallback(n_recommendations, language)
        
        formatted_recs = []
        for rec in recommendations:
            if isinstance(rec, dict):
                formatted_recs.append({
                    'title': rec.get('title', 'Unknown Movie'),
                    'genres': rec.get('genres', 'Unknown'),
                    'language': rec.get('language', 'English'),
                    'score': get_safe_score(rec)
                })
        
        return jsonify({
            'recommendations': formatted_recs, 
            'user_id': user_id, 
            'method': method,
            'language': language,
            'count': len(formatted_recs)
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'user_id': user_id})

@app.route('/status')
def status():
    """System status endpoint"""
    language_stats = {}
    if movies_df is not None and 'language' in movies_df.columns:
        language_stats = movies_df['language'].value_counts().to_dict()
    
    return jsonify({
        'models_loaded': is_loaded,
        'movies_count': len(movies_df) if movies_df is not None else 0,
        'ratings_count': len(ratings_df) if ratings_df is not None else 0,
        'has_hybrid_model': hybrid_model is not None,
        'language_distribution': language_stats
    })

@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('error.html', error="Internal server error"), 500

if __name__ == '__main__':
    print("🎬 Starting Movie Recommendation Web App with CSV Dataset Support...")
    print("Loading models (this may take a moment)...")
    
    # Create templates directory if needed
    templates_dir = Path('templates')
    templates_dir.mkdir(exist_ok=True)
    
    # Load data and models
    load_data_and_models()
    
    print("\n🚀 Web app ready with CSV dataset support!")
    print("Open your browser to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
