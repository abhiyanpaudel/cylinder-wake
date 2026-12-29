"""Resample a saved polar solution for the local wake viewer."""
import argparse
import base64
import json
import zlib
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from cylinder_wake import grid, ideal, strouhal, crossings

nx, ny = 257, 113
x, y = np.meshgrid(np.linspace(-1.75, 8.916666666666666, nx), np.linspace(7/3, -7/3, ny))
radius = np.hypot(x, y)
angle = np.arctan2(y, x) % (2*np.pi)


def image(psi, omega):
    nr, nt = psi.shape[0]-1, psi.shape[1]
    r, theta = grid(nr, nt)
    coords = [np.log(2*np.maximum(.5, radius))*nr/4, angle*nt/(2*np.pi)+2]

    def sample(a):
        return map_coordinates(np.pad(a, ((0, 0), (2, 2)), mode='wrap'),
                               coords, order=1, mode='nearest')

    vr = (np.roll(psi, -1, 1)-np.roll(psi, 1, 1))/(2*r*(2*np.pi/nt))
    vt = -np.gradient(psi, 4/nr, axis=0, edge_order=2)/r
    if omega is not None:
        vr[0] = vt[0] = 0
    u = sample(vr*np.cos(theta)-vt*np.sin(theta))
    v = sample(vr*np.sin(theta)+vt*np.cos(theta))
    w = sample(omega) if omega is not None else np.zeros_like(x)
    a = np.stack((w/4, u/2, v/2))
    a[:, radius < .5] = 0
    return np.rint(np.clip(a, -1, 1)*127+128).astype('uint8')


def export(source, dest):
    if source == 'ideal':
        r, theta = grid(192, 288)
        frames = [image(ideal(r, theta), None)]
        meta = dict(re=0, start=0, traces={})
    else:
        if Path(source).stem not in ('26', '100', '140'):
            raise ValueError('Select 26.npz, 100.npz or 140.npz for playback.')
        with np.load(source) as d:
            t, v, tf = d['t'], d['v'], d['frames']
            psi, w = d['psi'], d['w']
            first = t[-1]-24
            use = t >= .6*t[-1]-1e-9
            re = int(Path(source).stem)
            meta = dict(re=re, start=int(round(first)), traces={})
            for station in (2, 3, 5):
                signal = v[:, np.where(d['x'] == station)[0][0]]
                st = strouhal(t[use], signal[use])
                tc = crossings(t[use], signal[use]) if st is not None else []
                shown = signal[t >= first-1e-9]
                if len(shown) != 401:
                    raise ValueError('Use the production presets with 0.06 sampling.')
                meta['traces'][station] = dict(y=shown.round(7).tolist(), st=st,
                                               tc=np.round(tc, 7).tolist())
            target = first+.12*np.arange(201)
            indices = np.abs(tf[:, None]-target).argmin(axis=0)
            if not np.allclose(tf[indices], target):
                raise ValueError('Missing snapshots.')
            frames = [image(psi[i], w[i]) for i in indices]
    a = np.array(frames)
    a[1:] = np.diff(a, axis=0)
    meta.update(width=nx, height=ny, count=len(frames),
                field=base64.b64encode(zlib.compress(a.tobytes(), 8)).decode())
    Path(dest).write_text('wakeData('+json.dumps(meta, separators=(',', ':'))+');\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('dest')
    args = p.parse_args()
    export(args.source, args.dest)
