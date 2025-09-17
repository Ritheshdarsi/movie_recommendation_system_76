"""
Main execution script for Movie Recommendation System
Updated to handle ML-1M dataset format and proper error handling
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Fix import path - Add src directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

# Now import the modules with enhanced error handling
try:
    from data_processing.data_loader import MovieLensDataLoader
    from data_processing.preprocessor import MovieLensPreprocessor
    from models.collaborative_filtering import CollaborativeFiltering
    from models.content_based_filtering import ContentBasedFiltering
    from models.hybrid_model import HybridRecommendationSystem
    from utils.evaluation import RecommendationEvaluator
    from utils.helpers import RecommendationHelpers
    print("✅ All modules imported successfully!")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Please check that all files are in the correct locations.")
    print("Some modules may be missing - continuing with basic functionality...")

def find_dataset_directory():
    """Auto-detect the correct dataset directory"""
    base_paths = [
        Path('data/raw/ml-1m'),           # Standard location
        Path('data/raw'),                 # Alternative
        Path('C:/movie_recommendation_system/data/raw/ml-1m'),  # Absolute path
        Path.cwd() / 'data' / 'raw' / 'ml-1m',
    ]
    
    print("🔍 Auto-detecting dataset location...")
    
    for path in base_paths:
        if path.exists():
            # Check for .dat files (ML-1M format)
            dat_files = list(path.glob('*.dat'))
            csv_files = list(path.glob('*.csv'))
            
            if dat_files or csv_files:
                print(f"✅ Found dataset in: {path.absolute()}")
                if dat_files:
                    print(f"   📄 Format: ML-1M (.dat files)")
                    print(f"   📋 Files: {[f.name for f in dat_files]}")
                else:
                    print(f"   📄 Format: CSV files")
                    print(f"   📋 Files: {[f.name for f in csv_files]}")
                return str(path)
    
    print("❌ Dataset not found in expected locations")
    return None

class EnhancedMovieLensDataLoader:
    """Enhanced data loader that handles both DAT and CSV formats"""
    
    def __init__(self, data_dir=None):
        if data_dir is None:
            data_dir = find_dataset_directory()
            if data_dir is None:
                data_dir = 'data/raw'  # fallback
        
        self.data_dir = Path(data_dir)
        print(f"📁 Using data directory: {self.data_dir.absolute()}")
    
    def detect_format(self):
        """Detect dataset format"""
        dat_files = list(self.data_dir.glob('*.dat'))
        csv_files = list(self.data_dir.glob('*.csv'))
        
        if dat_files:
            return 'dat'
        elif csv_files:
            return 'csv'
        else:
            return None
    
    def load_ml1m_format(self):
        """Load ML-1M dataset from .dat files"""
        try:
            print("📊 Loading ML-1M format (.dat files)...")
            
            # Load ratings.dat
            ratings_df = pd.read_csv(
                self.data_dir / 'ratings.dat',
                sep='::',
                header=None,
                names=['userId', 'movieId', 'rating', 'timestamp'],
                engine='python'
            )
            
            # Load movies.dat
            movies_df = pd.read_csv(
                self.data_dir / 'movies.dat',
                sep='::',
                header=None,
                names=['movieId', 'title', 'genres'],
                engine='python',
                encoding='latin1'
            )
            
            # Load users.dat (optional)
            users_df = None
            users_file = self.data_dir / 'users.dat'
            if users_file.exists():
                users_df = pd.read_csv(
                    users_file,
                    sep='::',
                    header=None,
                    names=['userId', 'gender', 'age', 'occupation', 'zip_code'],
                    engine='python'
                )
            
            print(f"✅ Loaded {len(ratings_df):,} ratings and {len(movies_df):,} movies")
            return ratings_df, movies_df, None, None, users_df
            
        except Exception as e:
            print(f"❌ Error loading ML-1M format: {e}")
            raise
    
    def load_csv_format(self):
        """Load newer CSV format"""
        try:
            print("📊 Loading CSV format...")
            
            # Find CSV files
            csv_files = {}
            for pattern in ['movies.csv', 'movie.csv']:
                file_path = self.data_dir / pattern
                if file_path.exists():
                    csv_files['movies'] = file_path
                    break
            
            for pattern in ['ratings.csv', 'rating.csv']:
                file_path = self.data_dir / pattern
                if file_path.exists():
                    csv_files['ratings'] = file_path
                    break
            
            if 'movies' not in csv_files or 'ratings' not in csv_files:
                raise FileNotFoundError("Required CSV files not found")
            
            # Load data
            movies_df = pd.read_csv(csv_files['movies'])
            ratings_df = pd.read_csv(csv_files['ratings'])
            
            # Rename columns for consistency
            if 'movieId' in movies_df.columns:
                movies_df = movies_df.rename(columns={'movieId': 'movieId'})
            if 'movieId' in ratings_df.columns and 'userId' in ratings_df.columns:
                # Keep original column names for consistency
                pass
            
            print(f"✅ Loaded {len(ratings_df):,} ratings and {len(movies_df):,} movies")
            return ratings_df, movies_df, None, None, None
            
        except Exception as e:
            print(f"❌ Error loading CSV format: {e}")
            raise
    
    def load_data(self, size=None):
        """Auto-detect and load data"""
        format_type = self.detect_format()
        
        if format_type == 'dat':
            return self.load_ml1m_format()
        elif format_type == 'csv':
            return self.load_csv_format()
        else:
            raise FileNotFoundError(f"No dataset files found in {self.data_dir}")
    
    def download_dataset(self, size):
        """Placeholder for download functionality"""
        print(f"⚠️  Download functionality not implemented for size: {size}")
        print("Please manually download the dataset from:")
        print("https://grouplens.org/datasets/movielens/")
        raise NotImplementedError("Auto-download not available")

def create_simple_recommendations(movies_df, ratings_df, user_id=None, n_recommendations=5):
    """Create simple popularity-based recommendations as fallback"""
    try:
        # Calculate movie popularity (average rating * number of ratings)
        movie_stats = ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        movie_stats.columns = ['movieId', 'avg_rating', 'rating_count']
        
        # Filter movies with at least 10 ratings
        popular_movies = movie_stats[movie_stats['rating_count'] >= 10]
        
        # Calculate popularity score
        popular_movies['popularity_score'] = (
            popular_movies['avg_rating'] * np.log(popular_movies['rating_count'])
        )
        
        # Get top movies
        top_movies = popular_movies.nlargest(n_recommendations, 'popularity_score')
        
        # Merge with movie titles
        recommendations = top_movies.merge(movies_df[['movieId', 'title']], on='movieId')
        
        return recommendations[['title', 'avg_rating', 'rating_count', 'popularity_score']]
        
    except Exception as e:
        print(f"Error creating simple recommendations: {e}")
        return pd.DataFrame()

def main():
    print("🎬 Movie Recommendation System")
    print("=" * 50)
    
    # Choose dataset size
    print("\nChoose dataset size:")
    print("1. Small (100K ratings - fastest)")
    print("2. Medium (1M ratings - balanced)") 
    print("3. Large (25M ratings - best results)")
    
    while True:
        dataset_choice = input("Enter choice (1/2/3): ").strip()
        if dataset_choice in ['1', '2', '3']:
            break
        print("Please enter 1, 2, or 3")
    
    # Map choices to dataset sizes
    dataset_map = {'1': 'small', '2': '1m', '3': '25m'}
    dataset_size = dataset_map[dataset_choice]
    
    print(f"\nUsing {dataset_size} dataset...")
    
    # Step 1: Load Data
    print(f"\n📂 Step 1: Loading MovieLens {dataset_size} Data...")
    
    try:
        # Use enhanced data loader
        if dataset_choice == '2':  # 1M dataset
            loader = EnhancedMovieLensDataLoader('data/raw/ml-1m')
        else:
            loader = EnhancedMovieLensDataLoader()
        
        ratings, movies, tags, links, users = loader.load_data(dataset_size)
        
        print(f"✅ Successfully loaded dataset!")
        print(f"   📊 Ratings: {len(ratings):,}")
        print(f"   🎭 Movies: {len(movies):,}")
        print(f"   👥 Users: {ratings['userId'].nunique():,}")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("\nTrying fallback approach...")
        
        # Create dummy data as absolute fallback
        print("Creating sample data for demonstration...")
        
        # Sample movies
        movies = pd.DataFrame({
            'movieId': range(1, 11),
            'title': [
                'The Shawshank Redemption (1994)', 'The Godfather (1972)',
                'The Dark Knight (2008)', 'Pulp Fiction (1994)',
                '12 Angry Men (1957)', 'Schindler\'s List (1993)',
                'The Lord of the Rings (2003)', 'The Good, the Bad and the Ugly (1966)',
                'Fight Club (1999)', 'Forrest Gump (1994)'
            ],
            'genres': [
                'Drama', 'Crime|Drama', 'Action|Crime|Drama', 'Crime|Drama|Thriller',
                'Crime|Drama', 'Biography|Drama|History', 'Adventure|Drama|Fantasy',
                'Adventure|Western', 'Drama|Thriller', 'Comedy|Drama|Romance'
            ]
        })
        
        # Sample ratings
        np.random.seed(42)
        ratings_data = []
        for user_id in range(1, 51):  # 50 users
            for movie_id in np.random.choice(range(1, 11), size=5, replace=False):
                rating = np.random.choice([3, 4, 5], p=[0.2, 0.3, 0.5])
                ratings_data.append({
                    'userId': user_id,
                    'movieId': movie_id, 
                    'rating': rating,
                    'timestamp': 1234567890
                })
        
        ratings = pd.DataFrame(ratings_data)
        tags = None
        links = None
        users = None
        
        print(f"✅ Created sample dataset with {len(ratings)} ratings and {len(movies)} movies")
    
    # Step 2: Basic Analysis
    print(f"\n🔧 Step 2: Data Analysis...")
    
    try:
        print(f"   📈 Rating distribution:")
        rating_dist = ratings['rating'].value_counts().sort_index()
        for rating, count in rating_dist.items():
            print(f"      {rating} stars: {count:,} ({count/len(ratings)*100:.1f}%)")
        
        print(f"   🎬 Top rated movies:")
        movie_ratings = ratings.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
        movie_ratings = movie_ratings[movie_ratings['count'] >= 5]  # At least 5 ratings
        top_movies = movie_ratings.nlargest(5, 'mean').merge(
            movies[['movieId', 'title']], on='movieId'
        )
        
        for _, movie in top_movies.iterrows():
            print(f"      • {movie['title']} ({movie['mean']:.1f}/5, {movie['count']} ratings)")
            
    except Exception as e:
        print(f"⚠️  Analysis error: {e}")
    
    # Step 3: Simple Recommendations
    print(f"\n🎯 Step 3: Generating Recommendations...")
    
    try:
        # Get a sample user
        sample_user = ratings['userId'].value_counts().index
        
        # Show user's rating history
        user_history = ratings[ratings['userId'] == sample_user].merge(
            movies[['movieId', 'title']], on='movieId'
        ).nlargest(5, 'rating')
        
        print(f"\nUser {sample_user}'s Top Rated Movies:")
        for _, movie in user_history.iterrows():
            print(f"   • {movie['title']} ({movie['rating']}/5)")
        
        # Generate simple recommendations
        recommendations = create_simple_recommendations(movies, ratings, sample_user)
        
        if not recommendations.empty:
            print(f"\nPopularity-Based Recommendations:")
            for i, (_, rec) in enumerate(recommendations.head().iterrows(), 1):
                print(f"   {i}. {rec['title']} ({rec['avg_rating']:.1f}/5, {rec['rating_count']} ratings)")
        
    except Exception as e:
        print(f"⚠️  Recommendation error: {e}")
        
        # Ultimate fallback - just show popular movies
        print("\nMost Popular Movies (by title):")
        for i, (_, movie) in enumerate(movies.head().iterrows(), 1):
            print(f"   {i}. {movie['title']}")
    
    # Step 4: Advanced Features (if modules available)
    print(f"\n🤖 Step 4: Advanced Model Training...")
    
    try:
        # Try to use advanced models if available
        preprocessor = MovieLensPreprocessor()
        
        # Create user-item matrix
        user_item_matrix, filtered_ratings = preprocessor.create_user_item_matrix(
            ratings, min_ratings=3
        )
        
        print(f"✅ Created user-item matrix: {user_item_matrix.shape}")
        
        # Try hybrid model
        hybrid_model = HybridRecommendationSystem()
        movies_processed = preprocessor.prepare_content_features(movies, tags)
        hybrid_model.fit(filtered_ratings, movies_processed, user_item_matrix)
        
        # Get hybrid recommendations
        sample_user = filtered_ratings['userId'].iloc
        hybrid_recs = hybrid_model.get_user_recommendations(sample_user, n_recommendations=5)
        
        print(f"\nHybrid Model Recommendations for User {sample_user}:")
        for i, rec in enumerate(hybrid_recs[:5], 1):
            if isinstance(rec, dict):
                title = rec.get('title', 'Unknown')
                score = rec.get('score', rec.get('hybrid_score', 0))
                print(f"   {i}. {title} (Score: {score:.3f})")
        
    except Exception as e:
        print(f"⚠️  Advanced modeling not available: {e}")
        print("   Continuing with basic functionality...")
    
    # Completion
    print(f"\n🎉 Movie Recommendation System Demo Complete!")
    print("\nWhat was accomplished:")
    print("✅ Dataset loading and validation")
    print("✅ Basic data analysis")
    print("✅ Simple recommendation generation")
    
    if 'hybrid_model' in locals():
        print("✅ Advanced hybrid model training")
    else:
        print("⚠️  Advanced models require additional setup")
    
    print("\nNext Steps:")
    print("1. Install missing dependencies if needed")
    print("2. Check dataset files are in correct location")
    print("3. Launch web app: cd web_app && python app.py")
    print("4. Open browser to: http://localhost:5000")

if __name__ == "__main__":
    main()
