import unittest
import os
import tempfile
import numpy as np
import h5py
from imgtools.cte import ChromatinTracingExperiment
from imgtools.scf import SingleCellFeature
from imgtools.feature_extractor import FeatureExtractor
from imgtools.feature_extractor.features import bodies
from alabtools.utils import Genome

# Uneven voxels, as in the bodies segmented from the IF images
RES = np.array([0.103, 0.103, 0.25])


class TestBodies(unittest.TestCase):
    
    def setUp(self) -> None:
        # The FeatureExtractor writes a temporary folder in the current directory
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
    
    def tearDown(self) -> None:
        os.chdir(self.cwd)
        self.tmp.cleanup()
    
    def test_one_voxel(self) -> None:
        """ One voxel of size (0.5, 0.5, 0.25) centred in 0: outside, inside and on a face."""
        res = np.array([0.5, 0.5, 0.25])
        image = np.ones((1, 1, 1), dtype=int)
        points_dists = [
            ((1, 0, 0), 0.75), ((0, -1, 0), 0.75), ((0, 0, 1), 0.875),        # outside, in front of a face
            ((0.55, 0.65, 0), 0.5),                                          # outside, closest to an edge
            ((0, 0, 0), -0.125), ((0.2, 0, 0), -0.05), ((0, 0, 0.1), -0.025),  # inside
            ((0.25, 0, 0), 0), ((0, 0, -0.125), 0), ((0.25, 0.25, 0.125), 0),  # face and corner
        ]
        points, expected = zip(*points_dists)
        np.testing.assert_allclose(run_points(points, image, np.zeros(3), res), expected, rtol=0, atol=1e-12)
    
    def test_two_bodies(self) -> None:
        """ With two separate bodies, the closest one is taken."""
        image = np.zeros((21, 1, 1), dtype=int)
        image[0], image[20] = 1, 1
        res = np.ones(3)
        points = [(4, 0, 0), (9, 0, 0), (12, 0, 0), (19, 0, 0), (20, 0, 0)]
        np.testing.assert_allclose(run_points(points, image, np.zeros(3), res), [3.5, 8.5, 7.5, 0.5, -0.5], rtol=0, atol=1e-12)
    
    def test_image_border(self) -> None:
        """ A body cut by the image border is closed there, and spots can lie outside the image."""
        image = np.zeros((6, 5, 5), dtype=int)
        image[:3] = 1  # touches five borders of the image. x from -0.5 to 2.5
        res = np.ones(3)
        points_dists = [
            ((0, 2, 2), -0.5), ((1, 2, 2), -1.5), ((2.4, 2, 2), -0.1),  # inside
            ((-3, 2, 2), 2.5), ((2, 2, 104.5), 100), ((9, 2, 2), 6.5),  # outside the image
            ((5.5, 8.5, 2), 5),                                       # 3 in x, 4 in y
        ]
        points, expected = zip(*points_dists)
        np.testing.assert_allclose(run_points(points, image, np.zeros(3), res), expected, rtol=0, atol=1e-12)
    
    def test_random_bodies(self) -> None:
        """ Random bodies with uneven voxels and a fractional origin, against a brute-force calculation."""
        rng = np.random.default_rng(0)
        for fraction in [0.02, 0.1, 0.3, 0.6]:
            shape = rng.integers(5, 10, 3)
            image = (rng.random(shape) < fraction).astype(int)
            image[tuple(shape // 2)] = 1  # at least one voxel
            origin = rng.uniform(-50, 50, 3)
            # Points inside and around the image, plus points in the body voxels
            points = rng.uniform((origin - 4) * RES, (origin + shape + 3) * RES, (300, 3))
            voxels = np.argwhere(image)[rng.integers(0, image.sum(), 100)]
            points = np.vstack([points, (voxels + rng.uniform(-0.5, 0.5, (100, 3)) + origin) * RES])
            dists = run_points(points, image, origin, RES)
            expected = [brute_force_distance(point, image, origin, RES) for point in points]
            self.assertTrue(np.min(dists) < 0 < np.max(dists))
            np.testing.assert_allclose(dists, expected, rtol=0, atol=1e-10)
    
    def test_feature_extractor(self) -> None:
        """ Run through the FeatureExtractor: locus/copy order, several spots per locus, missing loci, empty body."""
        origin = np.array([565., 409., 7.])
        image = np.zeros((12, 10, 8), dtype=np.uint8)
        image[1:8, 1:8, 1:6] = 1
        image[10:12, 8:10, 6:8] = 1
        create_bodies_file('bodies.h5', {'cell1': {'A': image, 'Empty': 0 * image}, 'cell2': {'A': image, 'Empty': image}}, origin, RES)
        cte, spots = create_cte('test.cte.h5', ['cell1', 'cell2'], (origin - 1) * RES, (origin + 12) * RES)
        scf = SingleCellFeature('test.scf.h5', 'w')
        scf.add_data_from_cte(cte)
        config = {
            'features': {
                'A_dist': {'module': 'bodies', 'bodies_file': 'bodies.h5', 'body': 'A'},
                'Empty_dist': {'module': 'bodies', 'bodies_file': 'bodies.h5', 'body': 'Empty'},
            },
            'parallel': {'controller': 'serial'}
        }
        FeatureExtractor(cte, scf, config).run()
        
        # Expected matrix: average of the brute-force distances of the spots of each locus and copy
        expected = np.full(scf.get_expected_shape(), np.nan)
        for (i_cell, i_domain, i_trace), points in spots.items():
            expected[i_cell, i_domain, i_trace] = np.mean([brute_force_distance(p, image, origin, RES) for p in points])
        # Make sure that the random spots cover all the cases
        self.assertTrue(np.isnan(expected).any())
        self.assertLess(np.nanmin(expected), 0)
        self.assertGreater(np.nanmax(expected), 0)
        self.assertGreater(max(len(points) for points in spots.values()), 1)
        np.testing.assert_allclose(scf.get_feature('A_dist'), expected, rtol=0, atol=1e-6)
        # A body without voxels gives NaN in that cell only
        self.assertTrue(np.isnan(scf.get_feature('Empty_dist')[0]).all())
        np.testing.assert_array_equal(scf.get_feature('Empty_dist')[1], scf.get_feature('A_dist')[1])
        cte.close()
        scf.close()
    
    def test_single_number_resolution(self) -> None:
        """ A file with cubic voxels, where the resolution is a single number."""
        res, origin = 0.4, np.array([10, -4, 3])
        image = np.zeros((9, 9, 9), dtype=int)
        image[2:7, 2:7, 1:6] = 1
        create_bodies_file('bodies.h5', {'cell1': {'A': image}}, origin, res)
        cte, spots = create_cte('test.cte.h5', ['cell1'], (origin - 1) * res, (origin + 10) * res)
        feat_arr = bodies.run('cell1', cte, {'bodies_file': 'bodies.h5', 'body': 'A'}, np.full((len(cte.index), 2), np.nan), None)
        expected = np.full((len(cte.index), 2), np.nan)
        for (_, i_domain, i_trace), points in spots.items():
            expected[i_domain, i_trace] = np.mean([brute_force_distance(p, image, origin, np.full(3, res)) for p in points])
        self.assertTrue(np.nanmin(expected) < 0 < np.nanmax(expected))
        np.testing.assert_allclose(feat_arr, expected, rtol=0, atol=1e-10)
        cte.close()
    
    def test_errors(self) -> None:
        """ Missing file, missing cell, missing body."""
        image = np.ones((3, 3, 3), dtype=int)
        create_bodies_file('bodies.h5', {'cell1': {'A': image}}, np.zeros(3), RES)
        cte, _ = create_cte('test.cte.h5', ['cell1', 'cell2'], np.zeros(3), np.ones(3))
        for filename, cellID, body, message in [
            ('other.h5', 'cell1', 'A', 'does not exist'),
            ('bodies.h5', 'cell2', 'A', 'Cell cell2 not found'),
            ('bodies.h5', 'cell1', 'B', 'Body B not found'),
        ]:
            config = {'bodies_file': filename, 'body': body}
            with self.assertRaisesRegex(ValueError, message):
                bodies.run(cellID, cte, config, np.full((len(cte.index), 2), np.nan), None)
        cte.close()


def run_points(points: list, image: np.ndarray, origin: np.ndarray, res: np.ndarray) -> np.ndarray:
    """ Run the feature on a cell with one spot per locus, and return the distance of each spot."""
    n = len(points)
    genome = Genome(assembly='mm10', chroms=np.array(['chr1']), lengths=np.array([100 * n]), origins=np.array([0]))
    index = genome.bininfo_optimized(resolution=100)
    trace = {str(i): {'x': float(x), 'y': float(y), 'z': float(z), 'chrom': 'chr1', 'start': 100 * i, 'end': 100 * (i + 1), 'lum': 1.}
             for i, (x, y, z) in enumerate(points)}
    create_bodies_file('points.bodies.h5', {'cell1': {'A': image}}, origin, res)
    cte = ChromatinTracingExperiment('points.cte.h5', 'w')
    cte.set_data_attrs_index(data={'cell1': {'chr1': {'trace1': trace}}}, index=index)
    config = {'bodies_file': 'points.bodies.h5', 'body': 'A'}
    dists = bodies.run('cell1', cte, config, np.full((n, 1), np.nan), None)
    cte.close()
    return dists[:, 0]

def brute_force_distance(point: np.ndarray, image: np.ndarray, origin: np.ndarray, res: np.ndarray) -> float:
    """ Independent calculation: the smallest distance to all the faces between a body and a background voxel,
    negative if the point is in the box of a body voxel. No trees, no morphology."""
    body = set(map(tuple, np.argwhere(image)))
    best, inside = np.inf, False
    for voxel in body:
        low = (np.array(voxel) + origin - 0.5) * res
        high = low + res
        inside = inside or bool(np.all(low <= point) and np.all(point < high))
        for axis in range(3):
            for step, plane in [(-1, low[axis]), (1, high[axis])]:
                neighbor = list(voxel)
                neighbor[axis] += step
                if tuple(neighbor) in body:
                    continue
                # Closest point of the face: clip to the box, then move to the plane of the face
                closest = np.clip(point, low, high)
                closest[axis] = plane
                best = min(best, np.linalg.norm(point - closest))
    return -best if inside else best

def create_bodies_file(filename: str, images: dict, origin: np.ndarray, resolution: object) -> None:
    """ Create a bodies file from images[cellID][body]."""
    with h5py.File(filename, 'w') as f:
        f.attrs['resolution'] = resolution
        for cellID in images:
            f.create_dataset(f'{cellID}/origin', data=origin)
            for body, image in images[cellID].items():
                f.create_dataset(f'{cellID}/{body}/bimage', data=image)

def create_cte(filename: str, cellIDs: list, low: np.ndarray, high: np.ndarray) -> tuple:
    """ Create a CTE with random spots between low and high: 60 loci, 2 traces, 0 to 3 spots per locus and trace.
    Also returns the coordinates of the spots as {(i_cell, i_domain, i_trace): [xyz, ...]}."""
    rng = np.random.default_rng(1)
    genome = Genome(assembly='mm10', chroms=np.array(['chr1', 'chr2']),
                    lengths=np.array([4000, 2000]), origins=np.array([0, 0]))
    index = genome.bininfo_optimized(resolution=100)
    data, spots, spotID = {}, {}, 1
    for i_cell, cellID in enumerate(cellIDs):
        data[cellID] = {chrom: {'trace1': {}, 'trace2': {}} for chrom in genome.chroms}
        for i_domain in range(len(index)):
            chrom = str(index.chromstr[i_domain])
            for i_trace in range(2):
                for _ in range(rng.integers(0, 4)):
                    xyz = rng.uniform(low, high)
                    data[cellID][chrom][f'trace{i_trace + 1}'][str(spotID)] = {
                        'x': xyz[0], 'y': xyz[1], 'z': xyz[2], 'chrom': chrom,
                        'start': int(index.start[i_domain]), 'end': int(index.end[i_domain]), 'lum': 1.
                    }
                    spots.setdefault((i_cell, i_domain, i_trace), []).append(xyz)
                    spotID += 1
    cte = ChromatinTracingExperiment(filename, 'w')
    cte.set_data_attrs_index(data=data, index=index)
    return cte, spots


if __name__ == '__main__':
    unittest.main()
