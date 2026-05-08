import os
from src.data_generation import cluster_dataset
from src.simulate import simulate
from src.plot import plot_dataset

def main():
    os.makedirs('results/plots', exist_ok=True)

    dataset_params = {
        'n_points': 1000,
        'n_clusters': 10,
        'space_size': 200,
        'margin': 30.0,
        'noise_ratio': 0.05,
        'cluster_spread': 1.5,
        'min_cluster_size': 15,
        'dirichlet_alpha': 0.5,
        'shuffle_clusters': False,
        'variable_sizes': True,
        'seed': 42
    }

    algo_params = {
        'f': 150.0,
        'R': 15.0
    }

    betas = [1, 5, 20]
    prediction_error_rates = [0.0, 0.5]

    print("--- Generating Dataset ---")
    points, labels, centers = cluster_dataset(**dataset_params)

    print("Plotting dataset... (Close the window to continue simulation)")
    plot_dataset(
        points, labels, centers,
        title="Sanity Check",
    )

    print("--- Running Experiments ---")
    df_results = simulate(
        dataset_name="Sanity Check",
        n_points=dataset_params['n_points'],
        n_clusters=dataset_params['n_clusters'],
        noise_ratio=dataset_params['noise_ratio'],
        cluster_spread=dataset_params['cluster_spread'],
        shuffle_clusters=dataset_params['shuffle_clusters'],
        f=algo_params['f'],
        R=algo_params['R'],
        betas=betas,
        prediction_error_rates=prediction_error_rates,
        seed=dataset_params['seed']
    )

    print("\n--- Simulation Results ---")
    display_cols = ['prediction_error', 'beta', 'baseline_cost', 'predictive_cost']
    print(df_results[display_cols].to_string(index=False))

if __name__ == "__main__":
    main()