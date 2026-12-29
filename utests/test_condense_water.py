## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import condense_water, make_atmospheres
from cloud_renderer.domain_types import Domain

##
## === TEST SUITE
##


class TestCondenseWater(unittest.TestCase):

    def test_saturation_water_matches_tables(
        self,
    ) -> None:
        ## the vapour pressure over water is 611 Pa at 0 C, 2339 Pa at 20 C, and 4247 Pa at 30 C
        for temperature, vapour_pressure in [(273.15, 611.0), (293.15, 2339.0), (303.15, 4247.0)]:
            expected_water = 0.622 * vapour_pressure / (1.0e5 - 0.378 * vapour_pressure)
            saturation_water = condense_water.compute_saturation_water(temperature, 1.0e5)
            self.assertAlmostEqual(saturation_water / expected_water, 1.0, delta=0.005)

    def test_dry_air_has_no_liquid(
        self,
    ) -> None:
        self.assertEqual(condense_water.compute_liquid_water(290.0, 0.005, 9.0e4), 0.0)

    def test_what_is_left_is_exactly_saturated(
        self,
    ) -> None:
        liquid_water = condense_water.compute_liquid_water(285.0, 0.015, 9.0e4)
        self.assertGreater(liquid_water, 0.0)
        temperature = 285.0 + condense_water.HEATING_PER_WATER * liquid_water
        saturation_water = condense_water.compute_saturation_water(temperature, 9.0e4)
        self.assertAlmostEqual(0.015 - liquid_water, saturation_water, places=9)

    def test_lifted_air_makes_cloud_at_known_height(
        self,
    ) -> None:
        temperature = 299.0
        total_water = 0.014
        ## Bolton (1980) fitted the temperature at which lifted air saturates, to within 0.1 K
        vapour_pressure = total_water * 1.0e5 / (0.622 + 0.378 * total_water)
        cloud_temperature = 55.0 + 2840.0 / (
            3.5 * numpy.log(temperature) - numpy.log(vapour_pressure / 100.0) - 4.805
        )
        ## rising air cools by gravity / heat capacity, which is about 1 K every 100 m
        cooling_rate = make_atmospheres.GRAVITY / make_atmospheres.HEAT_CAPACITY
        expected_height = (temperature - cloud_temperature) / cooling_rate
        atmosphere = make_atmospheres.make_atmosphere(
            make_atmospheres.Sounding(
                heights=(0.0, 3000.0),
                theta=(temperature, temperature),
                total_water=(0.0, 0.0),
                surface_pressure=1.0e5,
            ),
            domain=Domain(
                extents=(10.0, 10.0, 3000.0),
                num_cells=(1, 1, 300),
            ),
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=numpy.full((1, 1, 300), temperature),
            total_water=numpy.full((1, 1, 300), total_water),
            atmosphere=atmosphere,
        )
        base_index = int(numpy.argmax(cloud_water[0, 0] > 0.0))
        self.assertAlmostEqual(float(atmosphere.heights[base_index]), expected_height, delta=20.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
