"""Per-object relative scaling of the semantic and geometric descriptors."""
import numpy as np


def pairwise_rms(rows):
    if len(rows) < 2:
        return 0.0
    centered = rows.astype(np.float64) - np.mean(rows, axis=0, dtype=np.float64)
    return float(np.sqrt(2 * np.sum(centered ** 2) / (len(rows) - 1)))


def fuse(semantic, u, active, beta, rms_tol, constant_f_scale):
    """Return clustering features, G, fallback reason and constant-F indicator."""
    if beta == 0:
        return semantic, None, None, False
    s_u = pairwise_rms(u[active])
    if not np.isfinite(s_u) or s_u <= rms_tol:
        return semantic, None, "degenerate_geometry_scale", False
    s_f = pairwise_rms(semantic[active])
    if not np.isfinite(s_f):
        raise ValueError("Nonfinite semantic scale")
    constant = s_f <= rms_tol
    g = u * ((constant_f_scale if constant else s_f) / s_u)
    return np.concatenate([semantic, beta * g], axis=1), g, None, constant
