"""Predicted analytic primitives in original ABC coordinates."""
import numpy as np

SLICES = {5: slice(0, 4), 1: slice(4, 8), 4: slice(8, 15), 3: slice(15, 22)}
TYPE_MAP = np.array([9, 1, 2, 3, 4, 5, 9, 9, 2, 9])
POLICY = dict(version="analytic_v1", axis_epsilon=1e-8, cones_enabled=False,
              cone_layout="unverified_cone_layout", residual="squared_physical_distance")


def geometry_types(raw):
    raw = np.asarray(raw)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValueError("expected integer type vector")
    mapped = np.full(raw.shape, -1, dtype=np.int64)
    known = (raw >= 0) & (raw < len(TYPE_MAP))
    mapped[known] = TYPE_MAP[raw[known]]
    return mapped


def decode_candidates(raw, params):
    kinds = geometry_types(raw)
    decoded = np.asarray(params, dtype=np.float64).copy()
    if decoded.shape != (len(raw), 22):
        raise ValueError("expected M by 22 parameters")
    reasons = np.full(len(raw), "unknown_type", dtype="U32")
    for i, kind in enumerate(kinds):
        if kind in (2, 9):
            reasons[i] = "unsupported_spline"
        elif kind == 3 and not POLICY["cones_enabled"]:
            reasons[i] = "unverified_cone_layout"
        elif kind in SLICES:
            values = decoded[i, SLICES[kind]]
            if not np.isfinite(values).all():
                reasons[i] = "nonfinite_slice"
                continue
            if kind in (4, 5) and values[-1] <= 0:
                reasons[i] = "invalid_radius"
                continue
            if kind == 3 and not 0 < values[-1] < np.pi / 2:
                reasons[i] = "invalid_angle"
                continue
            if kind != 5:
                direction = values[3:6] if kind == 3 else values[:3]
                norm = np.linalg.norm(direction)
                if norm <= POLICY["axis_epsilon"]:
                    reasons[i] = "zero_direction"
                    continue
                direction /= norm
                if kind == 1:
                    values[3] /= norm
            reasons[i] = "valid"
    return kinds, decoded, reasons


def primitive_squared_residual(points, kind, candidates):
    """Return [point, candidate] squared distances for one normalized type block."""
    p = np.asarray(points, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    sl = SLICES[kind]
    if p.ndim != 2 or p.shape[1] != 3 or c.ndim != 2 or c.shape[1] != sl.stop - sl.start:
        raise ValueError("invalid point or candidate block")
    if kind == 1:
        q = (p @ c[:, :3].T - c[:, 3]) ** 2
    elif kind == 5:
        q = (np.linalg.norm(p[:, None] - c[:, :3], axis=-1) - c[:, 3]) ** 2
    else:
        origin, axis = (c[:, 3:6], c[:, :3]) if kind == 4 else (c[:, :3], c[:, 3:6])
        v = p[:, None] - origin
        z = np.einsum("pji,ji->pj", v, axis)
        rho = np.linalg.norm(v - z[..., None] * axis, axis=-1)
        if kind == 4:
            q = (rho - c[:, 6]) ** 2
        else:
            cos, sin = np.cos(c[:, 6]), np.sin(c[:, 6])
            t = np.maximum(0, z * cos + rho * sin)
            q = (z - t * cos) ** 2 + (rho - t * sin) ** 2
    if not np.isfinite(q).all():
        raise ValueError("nonfinite physical residual")
    return q


def gaussian(q, sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid sigma")
    return np.exp(-q / (2 * sigma ** 2))
