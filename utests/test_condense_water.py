## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import condense_water, generate_atmospheres
from cloud_renderer.domain_types import Domain

##
## === TEST SUITE
##


class TestCondenseWater(unittest.TestCase):

    def test_saturation_water_matches_tables(
        self,
    ) -> None:
        ## the vapour pressure over water is 611 Pa at 0 C, 2339 Pa at 20 C, and 4247 Pa at 30 C
        for temperature_k, vapour_pressure in [(273.15, 611.0), (293.15, 2339.0), (303.15, 4247.0)]:
            expected_water = 0.622 * vapour_pressure / (1.0e5 - 0.378 * vapour_pressure)
            saturation_water_kg_per_kg = condense_water.compute_saturation_water(temperature_k, 1.0e5)
            self.assertAlmostEqual(saturation_water_kg_per_kg / expected_water, 1.0, delta=0.005)

    def test_saturation_water_over_ice_matches_tables(
        self,
    ) -> None:
        ## once all cloud is ice, the vapour pressure over it is 38.0 Pa at -30 C, and 12.8 Pa at -40 C
        for temperature_k, vapour_pressure in [(243.15, 38.0), (233.15, 12.84)]:
            expected_water = 0.622 * vapour_pressure / (4.0e4 - 0.378 * vapour_pressure)
            saturation_water_kg_per_kg = condense_water.compute_saturation_water(temperature_k, 4.0e4)
            self.assertAlmostEqual(saturation_water_kg_per_kg / expected_water, 1.0, delta=0.005)

    def test_ice_takes_over_as_it_gets_colder(
        self,
    ) -> None:
        """What is left after condensing is exactly saturated, whether it is droplets, a mixture, or ice."""
        for temperature_k, ice_fraction in [(280.0, 0.0), (258.15, 0.5), (230.0, 1.0)]:
            self.assertAlmostEqual(condense_water.compute_ice_fraction(temperature_k), ice_fraction)
            total_water_kg_per_kg = 1.3 * condense_water.compute_saturation_water(temperature_k, 5.0e4)
            cloud_water_kg_per_kg = condense_water.compute_condensed_water(
                temperature_k,
                total_water_kg_per_kg,
                5.0e4,
            )
            warm_temperature_k = condense_water.compute_temperature(temperature_k, cloud_water_kg_per_kg)
            self.assertAlmostEqual(
                (total_water_kg_per_kg - cloud_water_kg_per_kg) /
                condense_water.compute_saturation_water(warm_temperature_k, 5.0e4),
                1.0,
                places=4,
            )

    def test_dry_air_has_no_liquid(
        self,
    ) -> None:
        self.assertEqual(condense_water.compute_condensed_water(290.0, 0.005, 9.0e4), 0.0)

    def test_what_is_left_is_exactly_saturated(
        self,
    ) -> None:
        liquid_water_kg_per_kg = condense_water.compute_condensed_water(285.0, 0.015, 9.0e4)
        self.assertGreater(liquid_water_kg_per_kg, 0.0)
        temperature_k = 285.0 + condense_water.HEATING_PER_WATER_K * liquid_water_kg_per_kg
        saturation_water_kg_per_kg = condense_water.compute_saturation_water(temperature_k, 9.0e4)
        self.assertAlmostEqual(0.015 - liquid_water_kg_per_kg, saturation_water_kg_per_kg, places=9)

    def test_lifted_air_makes_cloud_at_known_height(
        self,
    ) -> None:
        temperature_k = 299.0
        total_water_kg_per_kg = 0.014
        ## Bolton (1980), Mon. Weather Rev. 108, 1046, fitted the temperature at which lifted air saturates, to within 0.1 K
        vapour_pressure = total_water_kg_per_kg * 1.0e5 / (0.622 + 0.378 * total_water_kg_per_kg)
        cloud_temperature = 55.0 + 2840.0 / (
            3.5 * numpy.log(temperature_k) - numpy.log(vapour_pressure / 100.0) - 4.805
        )
        ## rising air cools by gravity / heat capacity, which is about 1 K every 100 m
        cooling_rate = generate_atmospheres.GRAVITY_M_PER_S2 / generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K
        expected_height = (temperature_k - cloud_temperature) / cooling_rate
        atmosphere = generate_atmospheres.generate_atmosphere(
            generate_atmospheres.Sounding(
                heights_m=(0.0, 3000.0),
                potential_temperature_k=(temperature_k, temperature_k),
                total_water_kg_per_kg=(0.0, 0.0),
                surface_pressure_pa=1.0e5,
            ),
            domain=Domain(
                extents_m=(10.0, 10.0, 3000.0),
                num_cells=(1, 1, 300),
            ),
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_potential_temperature_k=numpy.full((1, 1, 300), temperature_k),
            total_water_kg_per_kg=numpy.full((1, 1, 300), total_water_kg_per_kg),
            atmosphere=atmosphere,
        )
        base_index = int(numpy.argmax(cloud_water_kg_per_kg[0, 0] > 0.0))
        self.assertAlmostEqual(float(atmosphere.heights_m[base_index]), expected_height, delta=20.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
