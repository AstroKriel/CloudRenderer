## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## local
from cloud_renderer import (
    cloud_conditions,
    condense_water,
    move_air,
    show_grown_clouds,
)
from cloud_renderer.cloud_conditions import CloudConditions

##
## === HELPERS
##

CELL_WIDTH: float = 100.0
NUM_CELLS: int = 36


def compute_cloud_top(
    conditions: CloudConditions,
) -> float:
    """Grow a cloud on a coarse grid that is one cell deep, and return the greatest height that it reaches."""
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        num_cells_z=NUM_CELLS,
        cell_width=CELL_WIDTH,
    )
    state = cloud_conditions.start_air(
        conditions,
        atmosphere=atmosphere,
        num_cells_x=NUM_CELLS,
        num_cells_y=1,
    )
    cloud_top = 0.0
    for end_time in numpy.arange(100.0, 1201.0, 100.0):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=float(end_time),
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        )
        is_cloudy = numpy.any(cloud_water > show_grown_clouds.MIN_CLOUD_WATER, axis=(0, 1))
        if bool(numpy.any(is_cloudy)):
            cloud_top = max(cloud_top, float(numpy.max(atmosphere.heights[is_cloudy])))
    return cloud_top


##
## === TEST SUITE
##


class TestCloudConditions(unittest.TestCase):

    def test_still_air_is_clear_for_every_type(
        self,
    ) -> None:
        for name, conditions in cloud_conditions.CLOUD_TYPES.items():
            with self.subTest(name=name):
                atmosphere = cloud_conditions.make_atmosphere(
                    conditions,
                    num_cells_z=NUM_CELLS,
                    cell_width=CELL_WIDTH,
                )
                cloud_water = condense_water.compute_cloud_water(
                    liquid_theta=atmosphere.theta[numpy.newaxis, numpy.newaxis, :],
                    total_water=atmosphere.total_water[numpy.newaxis, numpy.newaxis, :],
                    atmosphere=atmosphere,
                )
                numpy.testing.assert_array_equal(cloud_water, 0.0)

    def test_less_stable_air_grows_taller_clouds(
        self,
    ) -> None:
        self.assertGreater(
            compute_cloud_top(cloud_conditions.TOWERS),
            compute_cloud_top(cloud_conditions.SMALL_PUFFS) + 500.0,
        )

    def test_one_condition_can_be_changed(
        self,
    ) -> None:
        conditions = dataclasses.replace(cloud_conditions.TOWERS, wind_shear=0.004)
        self.assertEqual(conditions.theta_gradient, cloud_conditions.TOWERS.theta_gradient)
        atmosphere = cloud_conditions.make_atmosphere(
            conditions,
            num_cells_z=NUM_CELLS,
            cell_width=CELL_WIDTH,
        )
        state = cloud_conditions.start_air(
            conditions,
            atmosphere=atmosphere,
            num_cells_x=8,
            num_cells_y=8,
        )
        wind_differences = numpy.diff(state.velocity.x_faces, axis=2)
        numpy.testing.assert_allclose(wind_differences, 0.004 * CELL_WIDTH, rtol=1e-5)

    def test_cloudy_mixed_layer_is_rejected(
        self,
    ) -> None:
        conditions = CloudConditions(surface_water=0.025)
        with self.assertRaisesRegex(ValueError, "already cloudy"):
            cloud_conditions.make_atmosphere(
                conditions,
                num_cells_z=NUM_CELLS,
                cell_width=CELL_WIDTH,
            )

    def test_smaller_droplets_make_thicker_cloud(
        self,
    ) -> None:
        atmosphere = cloud_conditions.make_atmosphere(
            cloud_conditions.HEAPS,
            num_cells_z=NUM_CELLS,
            cell_width=CELL_WIDTH,
        )
        cloud_water = numpy.full((4, 4, NUM_CELLS), 1e-3)
        clouds = [
            show_grown_clouds.make_cloud(
                cloud_water,
                atmosphere=atmosphere,
                droplet_radius=_radius,
            ) for _radius in (5e-6, 10e-6)
        ]
        numpy.testing.assert_allclose(clouds[0].extinctions, 2.0 * clouds[1].extinctions)
        ## 1 g of water per kg of air, at 1.15 kg/m^3 near the ground
        self.assertAlmostEqual(float(clouds[1].extinctions[0, 0, 0]), 1.5 * 1.15e-3 / 1e-2, delta=0.005)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
