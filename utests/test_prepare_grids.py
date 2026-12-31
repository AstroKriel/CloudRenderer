## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box

## local
from cloud_renderer import prepare_grids
from cloud_renderer.cloud_types import Cloud

##
## === TEST SUITE
##


class TestDepthsTowards(unittest.TestCase):

    def test_only_cells_in_and_next_to_cloud_have_optical_depths(
        self,
    ) -> None:
        extinctions_per_m = numpy.zeros((12, 12, 12))
        extinctions_per_m[5:7, 5:7, 5:7] = 0.01
        cloud_grids = prepare_grids.generate_cloud_grids(
            Cloud(
                extinctions_per_m=extinctions_per_m,
                box=Box(
                    lower_corner=(0.0, 0.0, 0.0),
                    upper_corner=(1200.0, 1200.0, 1200.0),
                ),
            ),
        )
        depths = prepare_grids.compute_optical_depths((0.0, 0.0, 1.0), cloud_grids)
        ## from the centre of the lower cell: one cell, then half a cell in which the cloud thins out
        self.assertAlmostEqual(depths[5, 5, 5], 0.01 * (100.0 + 50.0))
        ## the cell below also looks through the half cell where the cloud starts
        self.assertAlmostEqual(depths[5, 5, 4], 0.01 * (50.0 + 100.0 + 50.0))
        ## two cells below, the light passes the same cloud, but no picture reads that
        self.assertEqual(depths[5, 5, 3], 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
