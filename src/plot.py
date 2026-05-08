import matplotlib.pyplot as plt
import numpy as np

def plot_dataset(points, labels, centers=None, title="Dataset Visualization", save_path=None):
    plt.figure(figsize=(8, 6))

    noise_mask = (labels == -1)
    if np.any(noise_mask):
        plt.scatter(points[noise_mask, 0], points[noise_mask, 1],
                    color='lightgrey', s=10, label='Noise', alpha=0.6)

    unique_clusters = np.unique(labels[labels != -1])
    cmap = plt.get_cmap('tab10')

    for i, cluster_id in enumerate(unique_clusters):
        cluster_mask = (labels == cluster_id)
        plt.scatter(points[cluster_mask, 0], points[cluster_mask, 1],
                    color=cmap(i % 10), s=20, label=f'Cluster {cluster_id}')

    if centers is not None:
        plt.scatter(centers[:, 0], centers[:, 1],
                    color='black', marker='X', s=100, edgecolor='white', label='True Centers')

    plt.title(title)
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")

    if len(unique_clusters) <= 10:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, format='pdf')
    else:
        plt.show()
    plt.close()
