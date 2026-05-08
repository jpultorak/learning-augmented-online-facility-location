import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_summary_results(summary_df, dataset_name, save_dir='results/plots/'):
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{dataset_name}_cost_plot.pdf')

    plt.figure(figsize=(8, 6))

    sns.lineplot(
        data=summary_df,
        x='beta',
        y='pred_total_mean',
        hue='prediction_error',
        marker='o',
        palette='tab10'
    )

    baseline_cost = summary_df['base_total_mean'].iloc[0]
    plt.axhline(y=baseline_cost, color='r', linestyle='--', label='Baseline Meyerson')

    plt.title(f'Total Cost vs Beta - {dataset_name} Environment')
    plt.xlabel('Beta')
    plt.ylabel('Mean Total Cost')

    plt.xticks(summary_df['beta'].unique())

    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles=handles, title='Prediction Error', loc='best')

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(save_path, format='pdf')
    plt.close()
