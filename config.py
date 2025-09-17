"""
Configuration file for Movie Recommendation System
"""
import os

class Config:
    # Data paths
    DATA_DIR = "data"
    RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
    
    # MovieLens dataset URLs
    MOVIELENS_URLS = {
        "small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
    }
    
    # Model parameters
    COLLABORATIVE_FILTERING_PARAMS = {
        "n_neighbors": 20,
        "metric": "cosine", 
        "algorithm": "brute"
    }
    
    # Large dataset parameters  
    COLLABORATIVE_FILTERING_PARAMS_25M = {
        "n_neighbors": 50,
        "metric": "cosine",
        "algorithm": "brute"
    }
    
    CONTENT_BASED_PARAMS = {
        "max_features": 5000,
        "stop_words": "english",
        "ngram_range": (1, 2)
    }
    
    # Large dataset content parameters
    CONTENT_BASED_PARAMS_25M = {
        "max_features": 10000,
        "stop_words": "english", 
        "ngram_range": (1, 3)
    }
    
    # Evaluation parameters
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Recommendation parameters
    N_RECOMMENDATIONS = 10
    MIN_RATINGS = 5
    MIN_RATINGS_25M = 20  # Higher threshold for large dataset
    
    # Hybrid model weights
    HYBRID_WEIGHTS = {
        "cf_weight": 0.6,
        "cb_weight": 0.4
    }
    
    # Performance settings
    SIMILARITY_CACHE = True
    USE_SPARSE_MATRICES = True
    ENABLE_PARALLEL_PROCESSING = True
    
    # Flask app configuration
    SECRET_KEY = "movie-recommender-secret-key-2024"
    DEBUG = True
    HOST = "localhost"
    PORT = 5000
    
    # Logging configuration
    LOG_LEVEL = "INFO"
    LOG_FILE = os.path.join("logs", "movie_recommender.log")
    
    @classmethod
    def get_params_for_dataset(cls, dataset_size):
        """Get appropriate parameters based on dataset size"""
        if dataset_size == '25m':
            return {
                'cf_params': cls.COLLABORATIVE_FILTERING_PARAMS_25M,
                'cb_params': cls.CONTENT_BASED_PARAMS_25M,
                'min_ratings': cls.MIN_RATINGS_25M
            }
        else:
            return {
                'cf_params': cls.COLLABORATIVE_FILTERING_PARAMS,
                'cb_params': cls.CONTENT_BASED_PARAMS,
                'min_ratings': cls.MIN_RATINGS
            }
 
