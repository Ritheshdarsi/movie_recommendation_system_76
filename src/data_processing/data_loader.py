"""
Enhanced MovieLens Data Loader supporting both CSV and DAT formats
"""

import os
import pandas as pd
from pathlib import Path

class MovieLensDataLoader:
    """Enhanced data loader supporting ml-1m (.dat) and newer CSV formats"""
    
    def __init__(self, data_dir='../data/raw'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def detect_dataset_format(self):
        """Detect whether dataset is in DAT or CSV format"""
        dat_files = list(self.data_dir.glob('*.dat'))
        csv_files = list(self.data_dir.glob('*.csv'))
        
        if dat_files:
            return 'dat', dat_files
        elif csv_files:
            return 'csv', csv_files
        else:
            return None, []
    
    def load_ml1m_dat_format(self):
        """Load ML-1M dataset from .dat files"""
        print(f"Loading ML-1M dataset from: {self.data_dir}")
        
        try:
            # Load ratings.dat
            ratings_file = self.data_dir / 'ratings.dat'
            if ratings_file.exists():
                ratings_df = pd.read_csv(
                    ratings_file,
                    sep='::',
                    header=None,
                    names=['user_id', 'movie_id', 'rating', 'timestamp'],
                    engine='python'
                )
                print(f"✅ Loaded {len(ratings_df):,} ratings from ratings.dat")
            else:
                raise FileNotFoundError("ratings.dat not found")
            
            # Load movies.dat
            movies_file = self.data_dir / 'movies.dat'
            if movies_file.exists():
                movies_df = pd.read_csv(
                    movies_file,
                    sep='::',
                    header=None,
                    names=['movie_id', 'title', 'genres'],
                    engine='python',
                    encoding='latin1'  # Handle special characters
                )
                print(f"✅ Loaded {len(movies_df):,} movies from movies.dat")
            else:
                raise FileNotFoundError("movies.dat not found")
            
            # Load users.dat (optional)
            users_df = None
            users_file = self.data_dir / 'users.dat'
            if users_file.exists():
                users_df = pd.read_csv(
                    users_file,
                    sep='::',
                    header=None,
                    names=['user_id', 'gender', 'age', 'occupation', 'zip_code'],
                    engine='python'
                )
                print(f"✅ Loaded {len(users_df):,} users from users.dat")
            
            return ratings_df, movies_df, None, None, None, users_df
            
        except Exception as e:
            print(f"❌ Error loading ML-1M dataset: {e}")
            raise
    
    def load_csv_format(self):
        """Load newer CSV format datasets"""
        print(f"Loading CSV dataset from: {self.data_dir}")
        
        # Your existing CSV loading logic here
        csv_files = {
            'movies': ['movies.csv', 'movie.csv'],
            'ratings': ['ratings.csv', 'rating.csv'],
            'tags': ['tags.csv', 'tag.csv'],
            'links': ['links.csv', 'link.csv']
        }
        
        found_files = {}
        for file_type, possible_names in csv_files.items():
            for name in possible_names:
                file_path = self.data_dir / name
                if file_path.exists():
                    found_files[file_type] = file_path
                    break
        
        if 'movies' not in found_files or 'ratings' not in found_files:
            raise FileNotFoundError("Required CSV files not found")
        
        # Load the files
        movies_df = pd.read_csv(found_files['movies'])
        ratings_df = pd.read_csv(found_files['ratings'])
        
        # Rename columns for consistency
        if 'movieId' in movies_df.columns:
            movies_df = movies_df.rename(columns={'movieId': 'movie_id'})
        if 'movieId' in ratings_df.columns:
            ratings_df = ratings_df.rename(columns={'movieId': 'movie_id', 'userId': 'user_id'})
        
        tags_df = None
        if 'tags' in found_files:
            tags_df = pd.read_csv(found_files['tags'])
            if 'movieId' in tags_df.columns:
                tags_df = tags_df.rename(columns={'movieId': 'movie_id', 'userId': 'user_id'})
        
        links_df = None
        if 'links' in found_files:
            links_df = pd.read_csv(found_files['links'])
            if 'movieId' in links_df.columns:
                links_df = links_df.rename(columns={'movieId': 'movie_id'})
        
        return ratings_df, movies_df, tags_df, links_df, None, None
    
    def load_data(self, size=None):
        """
        Auto-detect format and load data
        
        Returns:
            tuple: (ratings_df, movies_df, tags_df, links_df, genome_scores_df, users_df)
        """
        print(f"📂 Loading MovieLens data from: {self.data_dir.absolute()}")
        
        # Detect dataset format
        format_type, files = self.detect_dataset_format()
        
        if format_type == 'dat':
            print("🎬 Detected ML-1M format (.dat files)")
            return self.load_ml1m_dat_format()
        elif format_type == 'csv':
            print("📊 Detected CSV format")
            return self.load_csv_format()
        else:
            raise FileNotFoundError(f"No dataset files found in {self.data_dir}")
    
    def get_dataset_info(self):
        """Get information about the dataset"""
        format_type, files = self.detect_dataset_format()
        
        return {
            'data_directory': str(self.data_dir.absolute()),
            'format': format_type,
            'files_found': [f.name for f in files],
            'has_data': len(files) > 0
        }

# Quick test
def test_ml1m_loader():
    """Test the loader with ML-1M format"""
    loader = MovieLensDataLoader(data_dir='data/raw/ml-1m')
    
    try:
        info = loader.get_dataset_info()
        print(f"📁 Directory: {info['data_directory']}")
        print(f"📄 Format: {info['format']}")
        print(f"📋 Files: {info['files_found']}")
        
        if info['has_data']:
            ratings_df, movies_df, tags_df, links_df, genome_scores_df, users_df = loader.load_data()
            
            print(f"\n🎯 Successfully loaded ML-1M dataset!")
            print(f"   📊 Ratings: {len(ratings_df):,}")
            print(f"   🎭 Movies: {len(movies_df):,}")
            print(f"   👥 Users: {len(users_df):,}" if users_df is not None else "   👥 Users: Not loaded")
            
            return True, loader
        else:
            print("❌ No dataset files found")
            return False, None
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False, None

if __name__ == "__main__":
    test_ml1m_loader()
