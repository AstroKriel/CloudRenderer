## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import (
    condense_water,
    condition_types,
    drop_rain,
    generate_atmospheres,
    prepare_air,
)
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.grid_types import AirArray

##
## === HELPERS
##

DOMAIN: Domain = Domain(
    extents_m=(100.0, 100.0, 12_800.0),
    num_cells=(1, 1, 128),
)
## a cloud from 2 to 3 km, with droplets only
CLOUD_LAYERS: slice = slice(20, 30)


def compute_rates(
    cloud_water_kg_per_kg: float,
) -> tuple[Atmosphere, AirArray, AirArray]:
    """Put a cloud in still air; return how rain changes the heat and the water of each layer."""
    atmosphere = prepare_air.generate_atmosphere(condition_types.CUMULUS_MEDIOCRIS, domain=DOMAIN)
    cloud_water = numpy.zeros(DOMAIN.num_cells)
    cloud_water[0, 0, CLOUD_LAYERS] = cloud_water_kg_per_kg
    potential_temperature_rates, water_rates = drop_rain.compute_raining_rates(
        liquid_potential_temperature_k=atmosphere.potential_temperature_k[numpy.newaxis,
                                                                          numpy.newaxis, :].copy(),
        total_water_kg_per_kg=atmosphere.total_water_kg_per_kg[numpy.newaxis, numpy.newaxis, :] + cloud_water,
        cloud_water_kg_per_kg=cloud_water,
        atmosphere=atmosphere,
        density_profile=generate_atmospheres.compute_density_profile(atmosphere.densities_kg_per_m3),
    )
    return atmosphere, potential_temperature_rates[0, 0], water_rates[0, 0]


##
## === TEST SUITE
##


class TestDropRain(unittest.TestCase):

    def test_thin_cloud_does_not_rain(
        self,
    ) -> None:
        _, potential_temperature_rates, water_rates = compute_rates(
            0.9 * drop_rain.MIN_RAINING_WATER_KG_PER_KG
        )
        numpy.testing.assert_array_equal(water_rates, 0.0)
        numpy.testing.assert_array_equal(potential_temperature_rates, 0.0)

    def test_thick_cloud_rains_and_rain_partly_evaporates(
        self,
    ) -> None:
        atmosphere, potential_temperature_rates, water_rates = compute_rates(3e-3)
        ## the top of the cloud has no rain from above to sweep it up
        self.assertAlmostEqual(float(water_rates[CLOUD_LAYERS][-1]), -2e-6)
        ## further down, falling rain sweeps up more and more
        self.assertTrue(bool(numpy.all(numpy.diff(water_rates[CLOUD_LAYERS]) > 0.0)))
        numpy.testing.assert_array_equal(water_rates[CLOUD_LAYERS.stop:], 0.0)
        self.assertTrue(bool(numpy.all(water_rates[:CLOUD_LAYERS.start] > 0.0)))
        ## some reaches the ground, so the column loses water, but less than the cloud does
        layer_rates = atmosphere.densities_kg_per_m3 * water_rates
        self.assertLess(float(numpy.sum(layer_rates)), 0.0)
        self.assertGreater(float(numpy.sum(layer_rates)), float(numpy.sum(layer_rates[CLOUD_LAYERS])))
        ## it is too warm for ice here, so every kg carries the heat of evaporation
        numpy.testing.assert_allclose(
            potential_temperature_rates * atmosphere.temperature_ratio,
            -condense_water.HEATING_PER_WATER_K * water_rates,
        )

    def test_light_rain_all_evaporates_but_no_more(
        self,
    ) -> None:
        atmosphere, _, water_rates = compute_rates(1.001 * drop_rain.MIN_RAINING_WATER_KG_PER_KG)
        layer_rates = atmosphere.densities_kg_per_m3 * water_rates
        self.assertLessEqual(float(numpy.sum(layer_rates)), 1e-15)

    def test_heavier_rain_falls_faster(
        self,
    ) -> None:
        fall_speeds = [
            _flux / drop_rain.compute_rain_density(_flux, 1.2, 1.2) for _flux in (1e-4, 1e-2)
        ]
        ## a drizzle and a downpour
        self.assertGreater(fall_speeds[0], 2.0)
        self.assertGreater(fall_speeds[1], fall_speeds[0])
        self.assertLess(fall_speeds[1], 10.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
