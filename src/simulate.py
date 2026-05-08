import pandas as pd
from src.data_generation import cluster_dataset, get_predictions
from src.algorithms import run_meyerson, run_predictive_meyerson

def simulate(dataset_name, n_points, n_clusters, noise_ratio,
                   cluster_spread, shuffle_clusters, f, R, betas, prediction_error_rates, seed, n_runs=50):

    results = []

    for run in range(n_runs):
        current_seed = seed + run if seed is not None else None

        points, labels, centers = cluster_dataset(
            n_points=n_points,
            n_clusters=n_clusters,
            noise_ratio=noise_ratio,
            cluster_spread=cluster_spread,
            shuffle_clusters=shuffle_clusters,
            seed=current_seed
        )
        _, base_cost = run_meyerson(points, f)

        for error in prediction_error_rates:
            preds = get_predictions(points, R, error_rate=error)
            for beta in betas:
                _, pred_cost = run_predictive_meyerson(points, f, beta, preds, R)

                results.append({
                    'dataset_name': dataset_name,
                    'run_id': run,
                    'n_points': n_points,
                    'n_clusters': n_clusters,
                    'noise_ratio': noise_ratio,
                    'cluster_spread': cluster_spread,
                    'shuffle_clusters': shuffle_clusters,
                    'f': f,
                    'R': R,
                    'seed': current_seed,
                    'prediction_error': error,
                    'beta': beta,
                    'baseline_cost': base_cost,
                    'predictive_cost': pred_cost
                })

    return pd.DataFrame(results)