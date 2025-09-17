"""
Data Processing Module

Handles MovieLens dataset loading, preprocessing, and feature engineering.
"""

from .data_loader import MovieLensDataLoader
from .preprocessor import MovieLensPreprocessor

__all__ = [
    'MovieLensDataLoader',
    'MovieLensPreprocessor'
]
