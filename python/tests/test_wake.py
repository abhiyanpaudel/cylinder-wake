import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from cylinder_wake import grid, ideal, solve, probe, crossings, strouhal
from cylinder_wake.solver import poisson, stream, rhs


class Cylinder(unittest.TestCase):
    def test_ideal(self):
        r, theta = grid(64, 96)
        psi = ideal(r, theta)
        assert_allclose(psi, (r-.25/r)*np.sin(theta), atol=1e-13)
        assert_allclose(probe(psi, [2, 3, 5]), 0, atol=1e-13)

    def test_poisson(self):
        nr, nt = 32, 48
        r, theta = grid(nr, nt)
        psi = np.sin(3*np.pi*np.log(2*r)/4)*np.cos(4*theta)
        a = psi[1:-1]
        lap = (psi[2:]-2*a+psi[:-2])/(4/nr)**2
        lap += (np.roll(a, -1, 1)-2*a+np.roll(a, 1, 1))/(2*np.pi/nt)**2
        assert_allclose(stream(-lap, poisson(nr, nt)), a, atol=1e-13)

    def test_wall(self):
        r, theta = grid(32, 48)
        s = np.log(2*r)
        psi = (s**2+3*s**3)*np.sin(theta)
        w = np.zeros_like(psi)
        rhs(w, psi, r, 4/32, 2*np.pi/48, 100)
        assert_allclose(w[0], -2*np.sin(theta)/r[0]**2, atol=1e-13)

    def test_symmetry(self):
        states = list(solve(100, 32, 48, .001, 20, 10, seed=0))
        self.assertEqual(len(states), 3)
        for t, psi, w in states:
            assert_allclose(probe(psi, [2, 3, 5]), 0, atol=1e-12)
            assert_allclose(w[-1], 0)
            assert_allclose(psi[0], 0)

    def test_bad_parameters(self):
        for kw in [dict(nt=11), dict(re=-1), dict(dt=0)]:
            with self.assertRaises(ValueError):
                next(solve(**kw))


class Frequency(unittest.TestCase):
    def test_crossings(self):
        assert_allclose(crossings([0, 2, 4, 6], [-1, 3, -2, 0]), [.5, 6])
        with self.assertRaises(ValueError):
            crossings([0, 2, 1], [-1, 3, 2])

    def test_signal(self):
        t = np.arange(0, 30, .05)
        v = np.sin(2*np.pi*t/5)
        self.assertAlmostEqual(strouhal(t, v), .2)
        self.assertIsNone(strouhal(t, .001*v))
        self.assertIsNone(strouhal(t[:200], v[:200]))
        self.assertIsNone(strouhal(t, np.sin(t**2/20)))

    def test_saved_traces(self):
        data = Path(__file__).resolve().parents[2]/'data'
        for run, expected in [('26', None), ('coarse', .16355), ('100', .16407), ('140', .18124)]:
            a = np.loadtxt(data/(run+'.csv'), delimiter=',', skiprows=1)
            t, v2, v3, v5 = a[a[:, 0] >= .6*a[-1, 0]-1e-9].T
            if expected is None:
                for v in (v2, v3, v5):
                    self.assertIsNone(strouhal(t, v))
            else:
                self.assertAlmostEqual(strouhal(t, v3), expected, places=5)
                for v in (v2, v5):
                    self.assertAlmostEqual(strouhal(t, v), expected, delta=.001)


if __name__ == '__main__':
    unittest.main()
