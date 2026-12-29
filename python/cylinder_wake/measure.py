import numpy as np
from .solver import grid


def probe(psi, x):
    """Transverse velocity on the downstream centreline, in units of U."""
    nr, nt = psi.shape[0]-1, psi.shape[1]
    r = grid(nr, nt)[0][:, 0]
    if np.any((np.asarray(x) < r[1]) | (np.asarray(x) > r[-2])):
        raise ValueError("Probe must be inside the downstream grid.")
    v = (psi[:-2, 0]-psi[2:, 0])/(2*(4/nr)*r[1:-1])
    return np.interp(x, r[1:-1], v)


def crossings(t, v):
    t, v = np.asarray(t), np.asarray(v)
    if (t.ndim != 1 or v.shape != t.shape or np.any(np.diff(t) <= 0)
            or not np.isfinite(t).all() or not np.isfinite(v).all()):
        raise ValueError("Use finite samples with increasing time.")
    i = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    return t[i] - v[i]*(t[i+1]-t[i])/(v[i+1]-v[i])


def strouhal(t, v):
    """Mean frequency in D/U units for a resolved, nearly periodic trace."""
    t, v = np.asarray(t), np.asarray(v)
    tc = crossings(t, v)
    if len(tc) < 4 or np.ptp(v) < .01:
        return None
    periods = np.diff(tc)
    if periods.std()/periods.mean() > .05:
        return None
    return (len(tc)-1)/(tc[-1]-tc[0])
