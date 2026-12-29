"""Two-dimensional incompressible flow past a stationary cylinder. D = U = 1."""
import numpy as np
from scipy.fft import rfft, irfft, dst, idst


def grid(nr, nt):
    s = np.linspace(0., 4., nr+1)[:, None]
    theta = 2*np.pi*np.arange(nt)/nt
    return .5*np.exp(s), theta


def ideal(r, theta):
    try:
        from potential_flow import cylinder
    except ModuleNotFoundError as exc:
        if exc.name != 'potential_flow':
            raise
        return (r-.25/r)*np.sin(theta)
    _, psi, _, _ = cylinder(r*np.cos(theta), r*np.sin(theta), R=.5)
    psi = np.where(r == .5, 0., psi)
    return psi


def poisson(nr, nt):
    i = np.arange(1, nr)[:, None]
    j = np.arange(nt//2+1)
    a = (2*np.sin(np.pi*i/(2*nr))/(4/nr))**2
    b = (2*np.sin(np.pi*j/nt)/(2*np.pi/nt))**2
    return 1/(a+b)


def stream(rhs, inverse):
    a = dst(rhs, type=1, axis=0)
    b = irfft(rfft(a)*inverse)
    return idst(b, type=1, axis=0)


def rhs(w, psi, r, ds, da, re):
    # No slip at s = log(2r) = 0.
    w[0] = (psi[2]-8*psi[1])/(2*(r[0]*ds)**2)
    a = w[1:-1]
    wp, wm = np.roll(a, -1, 1), np.roll(a, 1, 1)
    qs = (psi[2:]-psi[:-2])/(2*ds)
    qa = (np.roll(psi[1:-1], -1, 1)-np.roll(psi[1:-1], 1, 1))/(2*da)
    adv = qs*(wp-wm)/(2*da) - qa*(w[2:]-w[:-2])/(2*ds)
    lap = (wp-2*a+wm)/da**2 + (w[2:]-2*a+w[:-2])/ds**2
    return (adv + lap/re)/r[1:-1]**2


def solve(re=100., nr=128, nt=192, dt=.0025, steps=48000, every=40, seed=.1):
    """Yield (t, psi, omega) at saved steps. Time is in units of D/U."""
    if (not np.isfinite([re, dt, seed]).all() or re <= 0 or dt <= 0
            or nr < 8 or nt < 8 or nt % 2 or every < 1 or steps < 0):
        raise ValueError("Use positive Re and dt, and an even angular grid.")
    r, theta = grid(nr, nt)
    base = ideal(r, theta)
    inv = poisson(nr, nt)
    ds, da = 4/nr, 2*np.pi/nt
    x, y = r*np.cos(theta), r*np.sin(theta)
    w = seed*np.exp(-8*((x-1)**2+y**2))
    w[[0, -1]] = 0.
    psi = base.copy()
    prev = None
    # Forward Euler for the first step, then Adams–Bashforth.
    for i in range(steps+1):
        psi[1:-1] = base[1:-1]+stream(r[1:-1]**2*w[1:-1], inv)
        f = rhs(w, psi, r, ds, da, re)
        if i % every == 0:
            if not np.isfinite(w).all():
                raise FloatingPointError("Unstable integration. Reduce dt.")
            yield i*dt, psi.copy(), w.copy()
        if i == steps:
            break
        w[1:-1] += dt*(f if prev is None else 1.5*f-.5*prev)
        prev = f
