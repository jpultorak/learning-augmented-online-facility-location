import pandas as pd
import numpy as np
from src.data_generation import cluster_dataset, get_predictions
from src.algorithms import run_meyerson, run_predictive_meyerson

def simulate(dataset_name, n_points, n_clusters, noise_ratio,
                   cluster_spread, shuffle, f, R, betas, prediction_error_rates, seed, min_cluster_size, n_runs=50):

    results = []

    for run in range(n_runs):
        current_seed = seed + run if seed is not None else None

        points, labels, centers = cluster_dataset(
            n_points=n_points,
            n_clusters=n_clusters,
            noise_ratio=noise_ratio,
            cluster_spread=cluster_spread,
            shuffle=shuffle,
            min_cluster_size=min_cluster_size,
            seed=current_seed
        )
        rng_state = np.random.get_state()
        base_facilities, base_total_cost, base_facility_cost, base_service_cost = run_meyerson(points, f)

        for error in prediction_error_rates:
            preds = get_predictions(points, R, error_rate=error)
            for beta in betas:
                np.random.set_state(rng_state)

                pred_facilities, pred_total_cost, pred_facility_cost, pred_service_cost = run_predictive_meyerson(points, f, beta, preds, R)

                results.append({
                    'dataset_name': dataset_name,
                    'run_id': run,
                    'n_points': n_points,
                    'n_clusters': n_clusters,
                    'noise_ratio': noise_ratio,
                    'cluster_spread': cluster_spread,
                    'shuffle': shuffle,
                    'f': f,
                    'R': R,
                    'seed': current_seed,
                    'prediction_error': error,
                    'beta': beta,
                    'base_n_facilities': len(base_facilities),
                    'base_total_cost': base_total_cost,
                    'base_facility_cost': base_facility_cost,
                    'base_service_cost': base_service_cost,
                    'pred_n_facilities': len(pred_facilities),
                    'pred_total_cost': pred_total_cost,
                    'pred_facility_cost': pred_facility_cost,
                    'pred_service_cost': pred_service_cost,
                    'predictive_cost': pred_total_cost,
                })

    return pd.DataFrame(results)

def generate_summary(df, save_path=None):

    group_cols = ['dataset_name', 'prediction_error', 'beta']

    summary = df.groupby(group_cols).agg(
        base_total_mean=('base_total_cost', 'mean'),
        base_total_std=('base_total_cost', 'std'),
        base_total_max=('base_total_cost', 'max'),

        pred_total_mean=('pred_total_cost', 'mean'),
        pred_total_std=('pred_total_cost', 'std'),
        pred_total_max=('pred_total_cost', 'max'),

        base_facility_cost_mean=('base_facility_cost', 'mean'),
        base_service_cost_mean=('base_service_cost', 'mean'),
        pred_facility_cost_mean=('pred_facility_cost', 'mean'),
        pred_service_cost_mean=('pred_service_cost', 'mean'),

        base_n_facility_mean=('base_n_facilities', 'mean'),
        pred_n_facility_mean=('pred_n_facilities', 'mean')
    ).reset_index()

    summary['improvement_pct'] = ((summary['base_total_mean'] - summary['pred_total_mean']) / summary['base_total_mean']) * 100

    summary = summary.round(2)

    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        summary.to_csv(save_path, index=False)

    return summary