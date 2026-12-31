## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

from scipy import ndimage as scipy_ndimage

## local
from cloud_renderer import measure_distances

##
## === TEST SUITE
##


class TestDistancesToCells(unittest.TestCase):

    def test_distances_match_scipy(
        self,
    ) -> None:
        random_generator = numpy.random.default_rng(1)
        cell_widths = (50.0, 80.0, 30.0)
        for target_fraction in (0.0005, 0.01, 0.3):
            is_target = random_generator.random((24, 17, 31)) < target_fraction
            is_target[3, 4, 5] = True
            scipy_distances = numpy.empty(is_target.shape)
            scipy_ndimage.distance_transform_edt(
                ~is_target,
                sampling=cell_widths,
                distances=scipy_distances,
            )
            numpy.testing.assert_allclose(
                measure_distances.compute_distances_to_cells(is_target, cell_widths),
                scipy_distances,
                rtol=1e-12,
            )

    def test_nothing_is_infinitely_far(
        self,
    ) -> None:
        distances = measure_distances.compute_distances_to_cells(
            numpy.zeros((3, 4, 5), dtype=bool),
            (1.0, 1.0, 1.0),
        )
        self.assertTrue(numpy.all(numpy.isinf(distances)))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
