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
from cloud_renderer.domain_types import Domain

##
## === HELPERS
##

CELL_WIDTH: float = 100.0
NUM_CELLS: int = 36
## one cell deep, which is quick to follow
DOMAIN: Domain = Domain(
    extents_m=(3600.0, 100.0, 3600.0),
    num_cells=(NUM_CELLS, 1, NUM_CELLS),
)


def compute_cloud_top(
    conditions: CloudConditions,
) -> float:
    """Grow a cloud on a coarse grid that is one cell deep, and return the greatest height that it reaches."""
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        domain=DOMAIN,
    )
    state = cloud_conditions.start_air(
        conditions,
        atmosphere=atmosphere,
    )
    cloud_top = 0.0
    for end_time_s in numpy.arange(100.0, 1201.0, 100.0):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time_s=float(end_time_s),
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_theta_k=state.liquid_theta_k,
            total_water_kg_per_kg=state.total_water_kg_per_kg,
            atmosphere=atmosphere,
        )
        is_cloudy = numpy.any(
            cloud_water_kg_per_kg > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG, axis=(0, 1)
        )
        if bool(numpy.any(is_cloudy)):
            cloud_top = max(cloud_top, float(numpy.max(atmosphere.heights_m[is_cloudy])))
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
                    domain=DOMAIN,
                )
                cloud_water_kg_per_kg = condense_water.compute_cloud_water(
                    liquid_theta_k=atmosphere.theta_k[numpy.newaxis, numpy.newaxis, :],
                    total_water_kg_per_kg=atmosphere.total_water_kg_per_kg[numpy.newaxis, numpy.newaxis, :],
                    atmosphere=atmosphere,
                )
                numpy.testing.assert_array_equal(cloud_water_kg_per_kg, 0.0)

    def test_less_stable_air_grows_taller_clouds(
        self,
    ) -> None:
        self.assertGreater(
            compute_cloud_top(cloud_conditions.TOWERS),
            compute_cloud_top(cloud_conditions.SMALL_PUFFS) + 500.0,
        )

    def test_tallest_cloud_follows_from_the_weather(
        self,
    ) -> None:
        """In more stable air, clouds stop lower down; none gets far into the stratosphere."""
        cloud_tops_m = [
            cloud_conditions.estimate_cloud_top(_conditions) for _conditions in
            (cloud_conditions.SMALL_PUFFS, cloud_conditions.HEAPS, cloud_conditions.TOWERS)
        ]
        self.assertEqual(cloud_tops_m, sorted(cloud_tops_m))
        self.assertGreater(cloud_tops_m[1], cloud_tops_m[0] + 3000.0)
        self.assertLess(cloud_tops_m[2], cloud_conditions.TOWERS.tropopause_height_m + 1000.0)

    def test_stratosphere_is_as_cold_as_the_tropopause(
        self,
    ) -> None:
        atmosphere = cloud_conditions.make_atmosphere(
            cloud_conditions.HEAPS,
            domain=Domain(
                extents_m=(100.0, 100.0, 16_000.0),
                num_cells=(1, 1, 160),
            ),
        )
        temperatures_k = atmosphere.theta_k * atmosphere.exner
        is_high = atmosphere.heights_m > cloud_conditions.HEAPS.tropopause_height_m
        self.assertGreater(float(temperatures_k[0]), 290.0)
        numpy.testing.assert_allclose(temperatures_k[is_high], temperatures_k[~is_high][-1], atol=0.5)

    def test_one_condition_can_be_changed(
        self,
    ) -> None:
        conditions = dataclasses.replace(cloud_conditions.TOWERS, wind_shear_per_s=0.004)
        self.assertEqual(conditions.theta_gradient_k_per_m, cloud_conditions.TOWERS.theta_gradient_k_per_m)
        atmosphere = cloud_conditions.make_atmosphere(
            conditions,
            domain=DOMAIN,
        )
        state = cloud_conditions.start_air(
            conditions,
            atmosphere=atmosphere,
        )
        wind_differences = numpy.diff(state.velocity_m_per_s.x_faces, axis=2)
        numpy.testing.assert_allclose(wind_differences, 0.004 * CELL_WIDTH, rtol=1e-5)

    def test_cloudy_mixed_layer_is_rejected(
        self,
    ) -> None:
        conditions = CloudConditions(surface_water_kg_per_kg=0.025)
        with self.assertRaisesRegex(ValueError, "already cloudy"):
            cloud_conditions.make_atmosphere(
                conditions,
                domain=DOMAIN,
            )

    def test_cells_too_tall_for_the_mixed_layer_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "too tall for a mixed layer"):
            cloud_conditions.make_atmosphere(
                cloud_conditions.HEAPS,
                domain=Domain(
                    extents_m=(6400.0, 6400.0, 4800.0),
                    num_cells=(4, 4, 3),
                ),
            )

    def test_distortions_name_what_is_wrong(
        self,
    ) -> None:
        for extents_m, num_cells, expected_patterns in [
            ((6400.0, 6400.0, 9600.0), (64, 64, 96), []),
            ((3200.0, 3200.0, 9600.0), (32, 32, 192), []),
            ((6400.0, 50.0, 9600.0), (64, 1, 96), []),
            ((1600.0, 6400.0, 9600.0), (16, 64, 96), ["1600 m wide"]),
            ((6400.0, 6400.0, 9600.0), (64, 64, 288), ["3.0 times"]),
            ((2000.0, 2000.0, 2000.0), (10, 10, 100), ["2000 m wide", "10.0 times", "2000 m tall"]),
        ]:
            with self.subTest(extents_m=extents_m, num_cells=num_cells):
                distortions = cloud_conditions.describe_distortions(
                    cloud_conditions.HEAPS,
                    domain=Domain(
                        extents_m=extents_m,
                        num_cells=num_cells,
                    ),
                )
                self.assertEqual(len(distortions), len(expected_patterns))
                for distortion, pattern in zip(distortions, expected_patterns, strict=True):
                    self.assertIn(pattern, distortion)

    def test_smaller_droplets_make_thicker_cloud(
        self,
    ) -> None:
        atmosphere = cloud_conditions.make_atmosphere(
            cloud_conditions.HEAPS,
            domain=Domain(
                extents_m=(400.0, 400.0, 3600.0),
                num_cells=(4, 4, NUM_CELLS),
            ),
        )
        cloud_water_kg_per_kg = numpy.full(atmosphere.domain.num_cells, 1e-3)
        clouds = [
            show_grown_clouds.make_cloud(
                cloud_water_kg_per_kg,
                atmosphere=atmosphere,
                droplet_radius_m=_radius,
            ) for _radius in (5e-6, 10e-6)
        ]
        numpy.testing.assert_allclose(clouds[0].extinctions_per_m, 2.0 * clouds[1].extinctions_per_m)
        ## 1 g of water per kg of air, at 1.15 kg/m^3 near the ground
        self.assertAlmostEqual(float(clouds[1].extinctions_per_m[0, 0, 0]), 1.5 * 1.15e-3 / 1e-2, delta=0.005)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
