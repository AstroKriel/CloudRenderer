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
from cloud_renderer.domain_types import Domain

##
## === TEST SUITE
##


class TestRoundOffSides(unittest.TestCase):

    def test_sides_become_clear_and_middle_stays(
        self,
    ) -> None:
        """The cells are twice as long along y, so the same distance covers half as many of them."""
        domain = Domain(
            extents_m=(2000.0, 3200.0, 400.0),
            num_cells=(20, 16, 4),
        )
        cloud_water_kg_per_kg = numpy.full(domain.num_cells, 1e-3)
        rounded_water = show_grown_clouds.round_off_sides(
            cloud_water_kg_per_kg,
            domain=domain,
            edge_width_m=400.0,
        )
        for side_water in (
                rounded_water[0],
                rounded_water[-1],
                rounded_water[:, 0],
                rounded_water[:, -1],
        ):
            numpy.testing.assert_array_equal(side_water, 0.0)
        numpy.testing.assert_array_equal(rounded_water[4:-4, 2:-2], 1e-3)
        self.assertTrue(bool(numpy.all(rounded_water[3] < 1e-3)))
        self.assertTrue(bool(numpy.all(rounded_water[:, 1] < 1e-3)))
        with self.assertRaisesRegex(ValueError, "edge_width_m"):
            show_grown_clouds.round_off_sides(
                cloud_water_kg_per_kg,
                domain=domain,
                edge_width_m=1100.0,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
