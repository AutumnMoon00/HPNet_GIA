"""Mean shift in raw Euclidean embedding space."""
import numpy as np
from sklearn.cluster import MeanShift


def cluster(embedding, bandwidth):
    x = np.asarray(embedding)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all() or not bandwidth > 0:
        raise ValueError("expected nonempty finite embeddings and positive bandwidth")
    if (x == x[0]).all():
        return np.zeros(len(x), dtype=np.int64)
    return MeanShift(bandwidth=bandwidth, bin_seeding=False, n_jobs=1).fit_predict(x)
