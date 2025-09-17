"""
Movie Recommendation System Package

A comprehensive recommendation system implementing collaborative filtering,
content-based filtering, and hybrid approaches.
"""

__version__ = "1.0.0"
__author__ = "Movie Recommendation Team"

from . import data_processing
from . import models
from . import utils
from . import visualization

__all__ = [
    'data_processing',
    'models', 
    'utils',
    'visualization'
]
