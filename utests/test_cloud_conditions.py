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
    check_regions,
    condense_water,
    condition_types,
    move_air,
    prepare_air,
    show_grown_clouds,
)
from cloud_renderer.condition_types import CloudConditions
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
    cloud_conditions: CloudConditions,
) -> float:
    """Grow a cloud on a coarse grid that is one cell deep, and return the greatest height that it reaches."""
    atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=DOMAIN)
    flow_fields = prepare_air.generate_bubble_in_wind(cloud_conditions, atmosphere=atmosphere)
    cloud_top = 0.0
    for end_time_s in numpy.arange(100.0, 1201.0, 100.0):
        flow_fields = move_air.advance_until(
            flow_fields,
            atmosphere=atmosphere,
            end_time_s=float(end_time_s),
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
            total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
            atmosphere=atmosphere,
        )
        is_cloudy = numpy.any(
            cloud_water_kg_per_kg > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG,
            axis=(0, 1),
        )
        has_cloud = bool(numpy.any(is_cloudy))
        if has_cloud:
            cloud_top = max(cloud_top, float(numpy.max(atmosphere.heights_m[is_cloudy])))
    return cloud_top


##
## === TEST SUITE
##


class TestCloudConditions(unittest.TestCase):

    def test_still_air_is_clear_for_every_type(
        self,
    ) -> None:
        for name, cloud_conditions in condition_types.CLOUD_TYPES.items():
            with self.subTest(name=name):
                atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=DOMAIN)
                cloud_water_kg_per_kg = condense_water.compute_cloud_water(
                    liquid_potential_temperature_k=atmosphere.potential_temperature_k[
                        numpy.newaxis,
                        numpy.newaxis,
                        :,
                    ],
                    total_water_kg_per_kg=atmosphere.total_water_kg_per_kg[numpy.newaxis, numpy.newaxis, :],
                    atmosphere=atmosphere,
                )
                numpy.testing.assert_array_equal(cloud_water_kg_per_kg, 0.0)

    def test_less_stable_air_grows_taller_clouds(
        self,
    ) -> None:
        self.assertGreater(
            compute_cloud_top(condition_types.CUMULUS_CONGESTUS),
            compute_cloud_top(condition_types.CUMULUS_HUMILIS) + 500.0,
        )

    def test_cirrus_layer_makes_ice_without_help_from_the_ground(
        self,
    ) -> None:
        """At the start there is ice in the cirrus layer and nothing below it, and without the layer nothing at all."""
        domain = Domain(
            extents_m=(6400.0, 6400.0, 12_800.0),
            num_cells=(32, 32, 64),
        )
        cirrus_layer = condition_types.CirrusLayer()
        for cloud_conditions, has_ice in [
            (condition_types.CUMULUS_MEDIOCRIS, True),
            (dataclasses.replace(condition_types.CUMULUS_MEDIOCRIS, cirrus_layer=None), False),
        ]:
            atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=domain)
            flow_fields = prepare_air.generate_perturbed_air(cloud_conditions, atmosphere=atmosphere)
            is_cloudy = condense_water.compute_cloud_water(
                liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
                total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
                atmosphere=atmosphere,
            ) > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
            is_layer = (atmosphere.heights_m > cirrus_layer.bottom_height_m -
                        prepare_air.CIRRUS_EDGE_M) & (atmosphere.heights_m < cirrus_layer.top_height_m)
            self.assertFalse(bool(numpy.any(is_cloudy[:, :, ~is_layer])))
            self.assertEqual(bool(numpy.any(is_cloudy)), has_ice)
            ## it is patchy
            self.assertLess(float(numpy.mean(numpy.any(is_cloudy, axis=2))), 0.9)

    def test_cirrus_layer_leaves_the_wind_near_the_ground_alone(
        self,
    ) -> None:
        atmosphere = prepare_air.generate_atmosphere(
            condition_types.CUMULUS_MEDIOCRIS,
            domain=Domain(
                extents_m=(400.0, 400.0, 12_800.0),
                num_cells=(4, 4, 128),
            ),
        )
        forcing = prepare_air.create_forcing(condition_types.CUMULUS_MEDIOCRIS, atmosphere=atmosphere)
        numpy.testing.assert_array_equal(forcing.average_wind_m_per_s[atmosphere.heights_m < 6900.0], 0.0)
        self.assertGreater(float(forcing.average_wind_m_per_s[-1]), 5.0)

    def test_upside_down_cirrus_layer_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`bottom_height_m`"):
            condition_types.CirrusLayer(
                bottom_height_m=9000.0,
                top_height_m=8000.0,
            )

    def test_tallest_cloud_follows_from_the_weather(
        self,
    ) -> None:
        """In more stable air, clouds stop lower down; none gets far into the stratosphere."""
        cloud_tops_m = [
            check_regions.estimate_cloud_top(_cloud_conditions) for _cloud_conditions in (
                condition_types.CUMULUS_HUMILIS,
                condition_types.CUMULUS_MEDIOCRIS,
                condition_types.CUMULUS_CONGESTUS,
            )
        ]
        self.assertEqual(cloud_tops_m, sorted(cloud_tops_m))
        self.assertGreater(cloud_tops_m[1], cloud_tops_m[0] + 3000.0)
        self.assertLess(cloud_tops_m[2], condition_types.CUMULUS_CONGESTUS.tropopause_height_m + 1000.0)

    def test_stratosphere_is_as_cold_as_the_tropopause(
        self,
    ) -> None:
        atmosphere = prepare_air.generate_atmosphere(
            condition_types.CUMULUS_MEDIOCRIS,
            domain=Domain(
                extents_m=(100.0, 100.0, 16_000.0),
                num_cells=(1, 1, 160),
            ),
        )
        temperatures_k = atmosphere.potential_temperature_k * atmosphere.temperature_ratio
        is_high = atmosphere.heights_m > condition_types.CUMULUS_MEDIOCRIS.tropopause_height_m
        self.assertGreater(float(temperatures_k[0]), 290.0)
        numpy.testing.assert_allclose(temperatures_k[is_high], temperatures_k[~is_high][-1], atol=0.5)

    def test_one_condition_can_be_changed(
        self,
    ) -> None:
        cloud_conditions = dataclasses.replace(condition_types.CUMULUS_CONGESTUS, wind_shear_per_s=0.004)
        self.assertEqual(
            cloud_conditions.potential_temperature_gradient_k_per_m,
            condition_types.CUMULUS_CONGESTUS.potential_temperature_gradient_k_per_m,
        )
        atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=DOMAIN)
        flow_fields = prepare_air.generate_bubble_in_wind(cloud_conditions, atmosphere=atmosphere)
        wind_differences = numpy.diff(flow_fields.velocity_m_per_s.x_faces, axis=2)
        numpy.testing.assert_allclose(wind_differences, 0.004 * CELL_WIDTH, rtol=1e-5)

    def test_cloudy_mixed_layer_is_rejected(
        self,
    ) -> None:
        cloud_conditions = CloudConditions(surface_water_kg_per_kg=0.025)
        with self.assertRaisesRegex(ValueError, "already cloudy"):
            prepare_air.generate_atmosphere(cloud_conditions, domain=DOMAIN)

    def test_cells_too_tall_for_the_mixed_layer_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "too tall for a mixed layer"):
            prepare_air.generate_atmosphere(
                condition_types.CUMULUS_MEDIOCRIS,
                domain=Domain(
                    extents_m=(6400.0, 6400.0, 4800.0),
                    num_cells=(4, 4, 3),
                ),
            )

    def test_distortions_name_what_is_wrong(
        self,
    ) -> None:
        for extents_m, num_cells, expected_problems in [
            ((6400.0, 6400.0, 12_800.0), (64, 64, 128), []),
            ((3200.0, 3200.0, 12_800.0), (32, 32, 256), []),
            ((6400.0, 50.0, 12_800.0), (64, 1, 128), []),
            ((1600.0, 6400.0, 12_800.0), (16, 64, 128), ["domain too narrow: 1600 m"]),
            ((6400.0, 6400.0, 12_800.0), (64, 64, 384), []),
            (
                (2000.0, 2000.0, 2000.0),
                (10, 10, 100),
                ["domain too narrow: 2000 m", "domain too short: 2000 m"],
            ),
        ]:
            with self.subTest(
                extents_m=extents_m,
                num_cells=num_cells,
            ):
                distortions = check_regions.describe_distortions(
                    condition_types.CUMULUS_MEDIOCRIS,
                    domain=Domain(
                        extents_m=extents_m,
                        num_cells=num_cells,
                    ),
                    width_fix="widen it",
                    height_fix="raise it",
                )
                self.assertEqual([_distortion.problem for _distortion in distortions], expected_problems)

    def test_smallest_region_width_makes_both_sides_wide_enough(
        self,
    ) -> None:
        for extents_m, num_cells, expected_width_m in [
            ((2000.0, 2000.0, 12_800.0), (20, 20, 128), 3000),
            ((2000.0, 1000.0, 12_800.0), (20, 10, 128), 6000),
            ((2000.0, 4000.0, 12_800.0), (20, 40, 128), 3000),
            ((2000.0, 50.0, 12_800.0), (20, 1, 128), 3000),
        ]:
            with self.subTest(
                extents_m=extents_m,
                num_cells=num_cells,
            ):
                self.assertEqual(
                    check_regions.compute_min_region_width(
                        Domain(
                            extents_m=extents_m,
                            num_cells=num_cells,
                        ),
                    ),
                    expected_width_m,
                )

    def test_ice_looks_thinner_than_droplets(
        self,
    ) -> None:
        atmosphere = prepare_air.generate_atmosphere(
            condition_types.CUMULUS_MEDIOCRIS,
            domain=Domain(
                extents_m=(400.0, 400.0, 12_800.0),
                num_cells=(4, 4, 128),
            ),
        )
        cloud_appearance = show_grown_clouds.CloudAppearance()
        cloud = show_grown_clouds.generate_cloud(
            numpy.full(atmosphere.domain.num_cells, 1e-4),
            atmosphere=atmosphere,
            cloud_appearance=cloud_appearance,
        )
        areas = cloud.extinctions_per_m[0, 0] / atmosphere.densities_kg_per_m3
        expected_ratio = 0.917 * cloud_appearance.crystal_radius_m / cloud_appearance.droplet_radius_m
        self.assertAlmostEqual(float(areas[0] / areas[100]), expected_ratio, places=6)

    def test_smaller_droplets_make_thicker_cloud(
        self,
    ) -> None:
        atmosphere = prepare_air.generate_atmosphere(
            condition_types.CUMULUS_MEDIOCRIS,
            domain=Domain(
                extents_m=(400.0, 400.0, 3600.0),
                num_cells=(4, 4, NUM_CELLS),
            ),
        )
        cloud_water_kg_per_kg = numpy.full(atmosphere.domain.num_cells, 1e-3)
        clouds = [
            show_grown_clouds.generate_cloud(
                cloud_water_kg_per_kg,
                atmosphere=atmosphere,
                cloud_appearance=show_grown_clouds.CloudAppearance(droplet_radius_m=_radius),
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
