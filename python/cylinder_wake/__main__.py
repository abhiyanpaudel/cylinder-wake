import argparse
import numpy as np
from . import solve, probe, strouhal


cases = {
    '26': (26, 128, 192, .0005, 120000, 120),
    '100': (100, 192, 288, .0012, 100000, 50),
    '140': (140, 192, 288, .0012, 100000, 50),
    'coarse': (100, 128, 192, .0025, 48000, 40),
}


def run(case, fields=False):
    re, nr, nt, dt, steps, every = cases[case]
    times, values, snapshots = [], [], []
    x = np.array([2., 3., 5.])
    for t, psi, w in solve(re, nr, nt, dt, steps, every):
        times.append(t)
        values.append(probe(psi, x))
        if fields and t >= steps*dt-24-1e-9:
            snapshots.append((t, psi.astype('f'), w.astype('f')))
    t, v = np.array(times), np.array(values)
    np.savetxt(case+'.csv', np.c_[t, v], delimiter=',',
               fmt='%.10g', header='tU/D,v2/U,v3/U,v5/U', comments='')
    if fields:
        np.savez(case+'.npz', t=t, x=x, v=v, frames=[s[0] for s in snapshots],
                 psi=[s[1] for s in snapshots], w=[s[2] for s in snapshots])
    use = t >= (.6*steps*dt-1e-9)
    st = strouhal(t[use], v[use, 1])
    print('Re =', re, '  St =', 'unresolved' if st is None else round(st, 5))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=cases)
    parser.add_argument('--fields', action='store_true')
    args = parser.parse_args()
    run(args.case, args.fields)
