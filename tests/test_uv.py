"""Synthetic regressions for geometric constraints and the native Python API."""
import time
import unittest

import numpy as np
import remi_uv


def surface(n):
    y, x = np.mgrid[:n, :n] / (n - 1)
    z = 0.04 * np.sin(x * 11) * np.cos(y * 13)
    p = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    i = np.arange(n*n, dtype=np.uint32).reshape(n, n)[:-1, :-1].ravel()
    t = np.stack((i, i+1, i+n+1, i, i+n+1, i+n), axis=-1).reshape(-1, 3)
    return p, t, np.arange(len(t), dtype=np.uint32) // 2


class UVTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0]], np.float32)
        self.t = np.array([[0,1,2], [0,2,3]], np.int32)

    def test_artist_and_material_boundaries(self):
        for kw in (dict(cuts=np.array([[2,0]])), dict(materials=np.array([1,2]))):
            out = remi_uv.unwrap(self.p, self.t, resolution=512, gap=8, **kw)
            self.assertEqual(out['stats']['chart_count'], 2)
            self.assertIn([0,2], out['seams'].tolist())
            self.assertGreaterEqual(out['stats']['minimum_gap_px'], 7.999)
            self.assertTrue(remi_uv.validate(self.p, self.t, out['uvs'], resolution=512, gap=8)['stats']['valid'])

    def test_unit_invariance_and_existing_uv(self):
        for size in (1e-8, 1., 1e8):
            out = remi_uv.unwrap(self.p * size, self.t, polygons=np.array([0,0]))
            self.assertEqual(out['stats']['chart_count'], 1)
            self.assertAlmostEqual(out['stats']['conformal_p95'], 1., places=5)
            self.assertAlmostEqual(out['stats']['packing_occupancy'], 1., places=5)
            self.assertNotIn([0,2], out['seams'].tolist())
            self.assertTrue(remi_uv.validate(self.p, self.t, 1. - out['uvs'])['stats']['valid'])

    def test_refuse_impossible_constraints(self):
        for options in (dict(resolution=1), dict(gap=-1), dict(threads=99),
                        dict(profile='unknown'), dict(materials=np.arange(3)),
                        dict(cuts=np.array([[0,2]]), polygons=np.array([0,0]))):
            with self.assertRaises(ValueError):
                remi_uv.unwrap(self.p, self.t, **options)
        for t in (np.array([[0,0,2]]), np.array([[0,1,-1]]), np.array([[0,1,4]])):
            with self.assertRaises(ValueError):
                remi_uv.unwrap(self.p, t)
        with self.assertRaises(ValueError):
            remi_uv.unwrap(self.p * np.nan, self.t)
        with self.assertRaises(ValueError):
            remi_uv.unwrap(self.p * 0, self.t)

    def test_stacked_diagnostics_bounded(self):
        t = np.tile(self.t[:1], (10001, 1))
        out = remi_uv.validate(self.p, t, self.p[t,:2], max_pairs=35)
        self.assertFalse(out['stats']['valid'])
        self.assertFalse(out['stats']['overlap_pairs_complete'])
        self.assertEqual(len(out['overlaps']), 35)

    def test_invalid_uv(self):
        corners = self.p[self.t,:2].copy()
        corners[1,2] = corners[0,1]
        stats = remi_uv.validate(self.p, self.t, corners)['stats']
        self.assertEqual(stats['flipped_triangles'], 1)
        self.assertFalse(stats['valid'])
        corners[0,0] = np.nan
        self.assertFalse(remi_uv.validate(self.p, self.t, corners)['stats']['valid'])

    def test_repeatable_across_worker_counts(self):
        p, t, polys = surface(52)
        a = remi_uv.unwrap(p, t, polygons=polys, threads=1)
        b = remi_uv.unwrap(p, t, polygons=polys, threads=4)
        for field in ('seams','uvs','chart_ids'):
            np.testing.assert_array_equal(a[field], b[field])

    def test_curved_100k_mesh(self):
        p, t, polys = surface(322)
        start = time.perf_counter()
        out = remi_uv.unwrap(p, t, polygons=polys, profile='NORMAL_BAKE')
        print(f"{len(p):,} vertices, {len(t):,} triangles in {time.perf_counter()-start:.3f}s")
        stats = remi_uv.validate(p, t, out['uvs'], polygons=polys, resolution=2048, gap=4)['stats']
        self.assertTrue(stats['valid'])
        self.assertEqual(stats['overlap_pairs'], 0)
        self.assertLess(stats['chart_count'], 100)
        self.assertLess(stats['conformal_p95'], 1.2)
        self.assertGreater(stats['packing_occupancy'], .4)
        np.testing.assert_array_equal(out['chart_ids'][::2], out['chart_ids'][1::2])
        np.testing.assert_array_equal(out['uvs'][::2,0], out['uvs'][1::2,0])
        np.testing.assert_array_equal(out['uvs'][::2,2], out['uvs'][1::2,1])


if __name__ == '__main__':
    unittest.main()
