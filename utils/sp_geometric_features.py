"""Label-independent internal geometry in original E0 node order."""
import numpy as np


NAMES = ["lambda1", "lambda2", "lambda3", "linearity", "planarity", "scattering",
         "surface_variation", "normal_var_rad", "log_point_count"]
SCHEMA = dict(version="geom_v1", names=NAMES, dtype="float32", coordinates="original ABC frame",
              units=["coordinate²"] * 3 + ["1"] * 4 + ["radian", "1"],
              covariance="population", tau="1e-12 * max(squared bbox diagonal, 1e-12)",
              normal="signed angle to E0 mean with deterministic cancellation fallback",
              masks=dict(P=[1]*7+[0, 0], N=[0]*7+[1, 0], S=[0]*8+[1],
                         ALL=[1]*9, CONTROL=[0]*9))


def extract(points, normals, membership, counts, representatives, fallback):
    p, v, u = (np.asarray(a, dtype=np.float64) for a in (points, normals, representatives))
    m = len(counts)
    if (p.shape != (len(membership), 3) or v.shape != p.shape or u.shape != (m, 3)
            or not m or membership.dtype.kind not in "iu" or membership.shape != (len(p),)
            or membership.min() < 0 or membership.max() >= m or np.any(counts <= 0)
            or not np.array_equal(np.bincount(membership, minlength=m), counts)
            or not np.isfinite(p).all()):
        raise ValueError("invalid point geometry or node membership")
    order = np.argsort(membership, kind="stable")
    starts = np.r_[0, counts.cumsum()[:-1]]
    p, v = p[order], v[order]
    center = np.add.reduceat(p, starts, axis=0) / counts[:, None]
    q = p - np.repeat(center, counts, axis=0)
    covariance = np.add.reduceat(q[:, :, None] * q[:, None, :], starts, axis=0) / counts[:, None, None]
    eigen = np.linalg.eigvalsh(covariance)[:, ::-1]
    extent = np.ptp(p, axis=0)
    tau = 1e-12 * max(extent @ extent, 1e-12)
    if eigen.min() < -tau:
        raise ValueError("covariance has a negative eigenvalue")
    eigen = np.maximum(eigen, 0)
    trace = eigen.sum(axis=1)
    active = trace > tau
    ratios = np.zeros((m, 4))
    a, b, c = eigen[active].T
    ratios[active] = np.column_stack(((a-b)/a, (b-c)/a, c/a, c/trace[active]))
    length = np.linalg.norm(v, axis=1)
    valid = np.isfinite(length) & (length > 1e-12)
    support = np.add.reduceat(valid.astype(np.int64), starts)
    ulen = np.linalg.norm(u, axis=1)
    if np.any(support == 0) or not np.isfinite(ulen).all() or np.any(ulen <= 1e-12):
        raise ValueError("invalid normal support or E0 representative")
    unit = np.zeros_like(v)
    unit[valid] = v[valid] / length[valid, None]
    cosine = np.einsum("ij,ij->i", unit, np.repeat(u/ulen[:, None], counts, axis=0))
    angles = np.where(valid, np.arccos(np.clip(cosine, -1, 1)), 0)
    mean_angle = np.add.reduceat(angles, starts) / support
    resultant = np.linalg.norm(np.add.reduceat(unit, starts, axis=0), axis=1) / support
    raw = np.column_stack((eigen, ratios, mean_angle, np.log1p(counts))).astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite geometry")
    return dict(sp_geom_raw=raw, sp_pca_degenerate=~active, sp_normal_fallback=fallback,
                sp_normal_valid_count=support, sp_normal_valid_fraction=(support/counts).astype("f4"),
                sp_normal_resultant=resultant.astype("f4"))
