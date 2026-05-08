from src.data_generation import cluster_dataset
from src.plot_results import plot_summary_results
from src.simulate import simulate, generate_summary
from src.plot import plot_dataset

def get_dense_params():
    dataset_name = "Dense"
    dataset_params = {
        'n_points': 1000,
        'n_clusters': 20,
        'space_size': 200,
        'margin': 30.0,
        'noise_ratio': 0.1,
        'cluster_spread': 5.0,
        'min_cluster_size': 10,
        'dirichlet_alpha': 0.5,
        'shuffle': True,
        'variable_sizes': False,
        'seed': 4242
    }
    return dataset_name, dataset_params

def get_sparse_params():
    dataset_name = "Sparse"
    dataset_params = {
        'n_points': 1000,
        'n_clusters': 10,
        'space_size': 200,
        'margin': 30.0,
        'noise_ratio': 0.1,
        'cluster_spread': 2.0,
        'min_cluster_size': 10,
        'dirichlet_alpha': 0.5,
        'shuffle': True,
        'variable_sizes': False,
        'seed': 42
    }
    return dataset_name, dataset_params

def get_noisy_params():
    dataset_name = "Sparse"
    dataset_params = {
        'n_points': 1000,
        'n_clusters': 10,
        'space_size': 200,
        'margin': 30.0,
        'noise_ratio': 1,
        'cluster_spread': 2.0,
        'min_cluster_size': 10,
        'dirichlet_alpha': 0.5,
        'shuffle': True,
        'variable_sizes': False,
        'seed': 42
    }
    return dataset_name, dataset_params

def main():
    dataset_name, dataset_params = get_dense_params()
    algo_params = {
        'f': 1000,
        'R': 15.0
    }

    betas = [1, 3, 5, 20]
    prediction_error_rates = [0.0, 0.1, 0.3, 0.5, 1]

    print("--- Generating Dataset ---")
    points, labels, centers = cluster_dataset(**dataset_params)

    print("Plotting dataset...")
    plot_dataset(
        points, labels, centers,
        title=dataset_name,
        save_path=f'results/plots/{dataset_name}.pdf'
    )

    print("--- Running Experiments ---")
    df_results = simulate(
        dataset_name=dataset_name,
        n_points=dataset_params['n_points'],
        n_clusters=dataset_params['n_clusters'],
        noise_ratio=dataset_params['noise_ratio'],
        cluster_spread=dataset_params['cluster_spread'],
        shuffle=dataset_params['shuffle'],
        f=algo_params['f'],
        R=algo_params['R'],
        betas=betas,
        prediction_error_rates=prediction_error_rates,
        min_cluster_size=dataset_params['min_cluster_size'],
        seed=dataset_params['seed'],
        n_runs=50
    )

    summary_df = generate_summary(df_results, save_path='results/summary_table.csv')
    plot_summary_results(summary_df, dataset_name=dataset_name)
    print(f"\n--- Summary Statistics for {dataset_name} dataset---")

    display_cols = [
        'prediction_error',
        'beta',
        'base_total_mean',
        'base_service_cost_mean',
        'pred_total_mean',
        'pred_service_cost_mean',
        'base_n_facility_mean',
        'pred_n_facility_mean',
        'improvement_pct'
    ]

    print(summary_df[display_cols].to_string(index=False))

if __name__ == "__main__":
    main()