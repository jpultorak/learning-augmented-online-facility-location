import numpy as np


def cluster_dataset(n_points, n_clusters, space_size=200, margin=30.0,
                     noise_ratio=0.1, cluster_spread=1.0, min_cluster_size=10, dirichlet_alpha=0.5,
                     shuffle_clusters=False, variable_sizes=True, seed=None):
    """
    Returns a 2D dataset composed of clusters generated with gaussian distribution, along with labels and centers
    """
    if seed is not None:
        np.random.seed(seed)

    points = []
    labels = []

    n_noise = int(n_points * noise_ratio)
    n_clustered = n_points - n_noise

    # Pure noise, equivalent to generating all points from uniform distribution
    if n_clustered <= 0:
        points = np.random.uniform(0, space_size, (n_noise, 2))
        labels = np.full(n_noise, -1)

        # no centers
        return points, labels, []

    if variable_sizes:
        if n_clustered < n_clusters * min_cluster_size:
            raise ValueError(f"Not enough points to guarantee minimum of {min_cluster_size} points per cluster.")


        remaining_points = n_clustered - (n_clusters * min_cluster_size)
        proportions = np.random.dirichlet(np.full(n_clusters, dirichlet_alpha))
        extra_sizes = np.round(proportions * remaining_points).astype(int)
        extra_sizes[-1] = remaining_points - np.sum(extra_sizes[:-1])

        sizes = extra_sizes + min_cluster_size
    else:
        sizes = np.full(n_clusters, n_clustered // n_clusters)
        sizes[-1] += n_clustered % n_clusters


    centers = np.random.uniform(margin, space_size - margin, (n_clusters, 2))

    for cluster_id, (center, size) in enumerate(zip(centers, sizes)):
        cluster_points = np.random.normal(loc=center, scale=cluster_spread, size=(size, 2))

        # Shuffle the cluster so that the center isn't always the first point
        np.random.shuffle(cluster_points)

        points.extend(cluster_points)
        labels.extend([cluster_id] * size)

    points = np.array(points)
    labels = np.array(labels)

    if n_noise > 0:
        noise_points = np.random.uniform(0, space_size, (n_noise, 2))
        noise_labels = np.full(n_noise, -1)

        insert_indices = np.random.randint(0, len(points), size=n_noise)
        points = np.insert(points, insert_indices, noise_points, axis=0)
        labels = np.insert(labels, insert_indices, noise_labels)

    if shuffle_clusters:
        shuffle_idx = np.random.permutation(len(points))
        points = points[shuffle_idx]
        labels = labels[shuffle_idx]

    return points, labels, centers


def get_predictions(points, R, error_rate=0.0):
    """
    This goes over every point and counts how many appear in the future in its radius. This count is then perturbed
    based on the number drawn from uniform distribution U[-error, +error]. If the true count is 0, it hallucinates clusters
    based on a coin flip.
    """
    n = len(points)
    predictions = np.zeros(n)

    for i in range(n):
        if i == n - 1:
            predictions[i] = 0
            continue

        future_points = points[i+1:]
        distances = np.linalg.norm(future_points - points[i], axis=1)
        true_count = np.sum(distances <= R)

        if error_rate > 0:
            perturbation = np.random.uniform(-error_rate, error_rate)
            noisy_count = true_count * (1.0 + perturbation)

            if true_count == 0 and np.random.rand() < error_rate:
                noisy_count += np.random.randint(1, 15)

            predictions[i] = max(0, int(noisy_count))
        else:
            predictions[i] = true_count

    return predictions
