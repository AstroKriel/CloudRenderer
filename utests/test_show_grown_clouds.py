## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import show_grown_clouds

##
## === TEST SUITE
##


class TestRoundOffSides(unittest.TestCase):

    def test_sides_become_clear_and_middle_stays(
        self,
    ) -> None:
        cloud_water = numpy.full((20, 16, 4), 1e-3)
        rounded_water = show_grown_clouds.round_off_sides(cloud_water, num_edge_cells=4)
        for side_water in (
                rounded_water[0],
                rounded_water[-1],
                rounded_water[:, 0],
                rounded_water[:, -1],
        ):
            numpy.testing.assert_array_equal(side_water, 0.0)
        numpy.testing.assert_array_equal(rounded_water[4:-4, 4:-4], 1e-3)
        with self.assertRaisesRegex(ValueError, "num_edge_cells"):
            show_grown_clouds.round_off_sides(cloud_water, num_edge_cells=9)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
