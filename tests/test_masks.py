"""Run from the repository root with PYTHONPATH=MASTER_RUN python -m unittest discover -s tests."""

import tempfile
import unittest

import cftime
import numpy as np
from netCDF4 import Dataset

from context import lpt


class TestMaskArrays(unittest.TestCase):
    def test_objects_at_same_time_share_mask(self):
        times = [cftime.datetime(2020, 1, 1, hour) for hour in (0, 6)]
        with tempfile.TemporaryDirectory() as directory:
            with Dataset(directory + '/2020010106.nc', 'w') as ds:
                ds.createDimension('object', 2)
                ds.createDimension('point', 1)
                for name, values in [('pixels_x', [0, 2]), ('pixels_y', [1, 0])]:
                    ds.createVariable(name, 'i4', ('object', 'point'))[:, 0] = values

            for detailed, name in [(False, 'mask'), (True, 'mask_at_end_time')]:
                with self.subTest(detailed=detailed):
                    masks = lpt.masks.initialize_mask_arrays(
                        2, 3, len(times), detailed, False, 24, False)
                    result = lpt.masks.fill_mask_arrays(
                        [20200101060000, 20200101060001], times, masks,
                        directory, '%Y%m%d%H.nc', detailed, 24, 6, False, 1, 1,
                        nproc=2)
                    self.assertEqual(result[name][0].nnz, 0)
                    self.assertEqual(result[name][1].dtype, result[name][0].dtype)
                    np.testing.assert_array_equal(
                        result[name][1].toarray(), [[0, 0, 1], [1, 0, 0]])
