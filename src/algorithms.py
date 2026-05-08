import numpy as np

def run_meyerson(points, f):
    facilities = []
    cost = 0.0

    for x in points:
        if not facilities:
            facilities.append(x)
            cost += f
            continue

        distances = np.linalg.norm(np.array(facilities) - x, axis=1)
        d = np.min(distances)

        p = min(1.0, d / f)
        if np.random.rand() < p:
            facilities.append(x)
            cost += f
        else:
            cost += d

    return facilities, cost

def run_predictive_meyerson(points, f, beta, predictions, R):
    facilities = []
    cost = 0.0

    for i, x in enumerate(points):
        if not facilities:
            facilities.append(x)
            cost += f
            continue

        distances = np.linalg.norm(np.array(facilities) - x, axis=1)
        d = np.min(distances)


        if d < R:
            p = min(1.0, d / f)
        else:
            N_t = predictions[i]
            q_t = min(1.0, (N_t * max(0.0, d - R)) / (f + N_t*R))
            p = min(1.0, (d / f) * (beta ** q_t))

        if np.random.rand() < p:
            facilities.append(x)
            cost += f
        else:
            cost += d

    return facilities, cost
