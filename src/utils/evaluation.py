"""
Evaluation utilities for recommendation systems
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class RecommendationEvaluator:
    def __init__(self):
        self.results = {}

    def calculate_rmse(self, y_true, y_pred):
        """Calculate Root Mean Square Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))

    def calculate_mae(self, y_true, y_pred):
        """Calculate Mean Absolute Error"""
        return mean_absolute_error(y_true, y_pred)

    def precision_at_k(self, recommended_items, relevant_items, k=10):
        """Calculate Precision@K"""
        if k == 0:
            return 0
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_recommended / min(k, len(recommended_k))

    def recall_at_k(self, recommended_items, relevant_items, k=10):
        """Calculate Recall@K"""
        if len(relevant_items) == 0:
            return 0
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_recommended / len(relevant_items)

    def f1_at_k(self, recommended_items, relevant_items, k=10):
        """Calculate F1@K"""
        precision = self.precision_at_k(recommended_items, relevant_items, k)
        recall = self.recall_at_k(recommended_items, relevant_items, k)

        if precision + recall == 0:
            return 0
        return 2 * (precision * recall) / (precision + recall)

    def ndcg_at_k(self, recommended_items, relevant_items, k=10):
        """Calculate Normalized Discounted Cumulative Gain@K"""
        def dcg_at_k(r, k):
            r = np.asarray(r)[:k]
            if r.size:
                return np.sum(r / np.log2(np.arange(2, r.size + 2)))
            return 0

        recommended_k = recommended_items[:k]
        relevance = [1 if item in relevant_items else 0 for item in recommended_k]

        dcg = dcg_at_k(relevance, k)
        idcg = dcg_at_k(sorted([1] * min(len(relevant_items), k), reverse=True), k)

        if idcg == 0:
            return 0
        return dcg / idcg

    def evaluate_recommendations(self, recommendations_dict, test_ratings, k_values=[5, 10, 20]):
        """Evaluate recommendation quality using multiple metrics"""
        results = defaultdict(list)

        # Group test ratings by user
        user_test_items = test_ratings.groupby('userId')['movieId'].apply(list).to_dict()

        for user_id, test_items in user_test_items.items():
            if user_id in recommendations_dict:
                recommended_items = [
                    rec['movieId'] if isinstance(rec, dict) else rec[0] 
                    for rec in recommendations_dict[user_id]
                ]

                # Relevant items are those rated >= 4.0 in test set
                relevant_items = test_ratings[
                    (test_ratings['userId'] == user_id) & 
                    (test_ratings['rating'] >= 4.0)
                ]['movieId'].tolist()

                for k in k_values:
                    results[f'precision@{k}'].append(
                        self.precision_at_k(recommended_items, relevant_items, k)
                    )
                    results[f'recall@{k}'].append(
                        self.recall_at_k(recommended_items, relevant_items, k)
                    )
                    results[f'f1@{k}'].append(
                        self.f1_at_k(recommended_items, relevant_items, k)
                    )
                    results[f'ndcg@{k}'].append(
                        self.ndcg_at_k(recommended_items, relevant_items, k)
                    )

        # Calculate average metrics
        avg_results = {}
        for metric, values in results.items():
            avg_results[metric] = np.mean(values) if values else 0

        return avg_results

    def evaluate_rating_prediction(self, model, test_ratings):
        """Evaluate rating prediction accuracy"""
        predictions = []
        actuals = []

        for _, row in test_ratings.iterrows():
            try:
                pred = model.predict_rating(row['userId'], row['movieId'])
                if pred is not None:
                    predictions.append(pred)
                    actuals.append(row['rating'])
            except:
                continue

        if not predictions:
            return {'mae': float('inf'), 'rmse': float('inf'), 'coverage': 0}

        mae = self.calculate_mae(actuals, predictions)
        rmse = self.calculate_rmse(actuals, predictions)
        coverage = len(predictions) / len(test_ratings)

        return {
            'mae': mae,
            'rmse': rmse,
            'coverage': coverage,
            'num_predictions': len(predictions)
        }

    def compare_models(self, models_dict, test_ratings, k_values=[5, 10]):
        """Compare multiple recommendation models"""
        comparison_results = {}

        for model_name, model in models_dict.items():
            print(f"Evaluating {model_name}...")

            # Get recommendations for all test users
            test_users = test_ratings['userId'].unique()
            recommendations_dict = {}

            for user_id in test_users[:100]:  # Limit for performance
                try:
                    recs = model.get_user_recommendations(user_id, n_recommendations=20)
                    recommendations_dict[user_id] = recs
                except:
                    continue

            # Evaluate recommendations
            rec_metrics = self.evaluate_recommendations(recommendations_dict, test_ratings, k_values)

            # Evaluate rating predictions
            rating_metrics = self.evaluate_rating_prediction(model, test_ratings.sample(1000))

            # Combine results
            comparison_results[model_name] = {**rec_metrics, **rating_metrics}

        return comparison_results

    def plot_comparison_results(self, comparison_results):
        """Plot comparison results"""
        if not comparison_results:
            print("No results to plot")
            return

        models = list(comparison_results.keys())
        metrics = ['precision@10', 'recall@10', 'f1@10', 'ndcg@10', 'mae', 'rmse']

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for i, metric in enumerate(metrics):
            values = [comparison_results[model].get(metric, 0) for model in models]
            axes[i].bar(models, values)
            axes[i].set_title(f'{metric.upper()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.show()

    def coverage_analysis(self, model, ratings_df, sample_size=1000):
        """Analyze recommendation coverage"""
        users_sample = ratings_df['userId'].unique()[:sample_size]

        recommended_items = set()
        total_recommendations = 0
        successful_recommendations = 0

        for user_id in users_sample:
            try:
                recs = model.get_user_recommendations(user_id, n_recommendations=10)
                if recs:
                    successful_recommendations += 1
                    for rec in recs:
                        movie_id = rec['movieId'] if isinstance(rec, dict) else rec[0]
                        recommended_items.add(movie_id)
                        total_recommendations += 1
            except:
                continue

        total_items = ratings_df['movieId'].nunique()
        catalog_coverage = len(recommended_items) / total_items
        user_coverage = successful_recommendations / len(users_sample)

        return {
            'catalog_coverage': catalog_coverage,
            'user_coverage': user_coverage,
            'unique_recommendations': len(recommended_items),
            'total_items': total_items,
            'avg_recommendations_per_user': total_recommendations / successful_recommendations if successful_recommendations > 0 else 0
        }