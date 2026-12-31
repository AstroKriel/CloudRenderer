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
    drop_ice,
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


def compute_rates(
    *,
    cloud_index: int,
    cloud_water_kg_per_kg: float,
) -> tuple[Atmosphere, AirArray, AirArray]:
    """Put cloud in one layer of still air; return how falling changes the heat and the water of each layer."""
    atmosphere = prepare_air.generate_atmosphere(condition_types.CUMULUS_MEDIOCRIS, domain=DOMAIN)
    cloud_water = numpy.zeros(DOMAIN.num_cells)
    cloud_water[0, 0, cloud_index] = cloud_water_kg_per_kg
    potential_temperature_rates, water_rates = drop_ice.compute_ice_falling_rates(
        liquid_potential_temperature_k=atmosphere.potential_temperature_k[
            numpy.newaxis,
            numpy.newaxis,
            :,
        ].copy(),
        cloud_water_kg_per_kg=cloud_water,
        atmosphere=atmosphere,
        density_profile=generate_atmospheres.compute_density_profile(atmosphere.densities_kg_per_m3),
    )
    return atmosphere, potential_temperature_rates[0, 0], water_rates[0, 0]


##
## === TEST SUITE
##


class TestDropIce(unittest.TestCase):

    def test_ice_falls_into_the_layer_below(
        self,
    ) -> None:
        atmosphere, potential_temperature_rates, water_rates = compute_rates(
            cloud_index=100,
            cloud_water_kg_per_kg=1e-4,
        )
        densities_kg_per_m3 = atmosphere.densities_kg_per_m3
        self.assertEqual(numpy.flatnonzero(water_rates).tolist(), [99, 100])
        self.assertGreater(water_rates[99], 0.0)
        ## what one layer loses, the other gains
        self.assertAlmostEqual(
            float(numpy.sum(densities_kg_per_m3 * water_rates)) /
            float(densities_kg_per_m3[99] * water_rates[99]),
            0.0,
        )
        fall_speed = -water_rates[100] / 1e-4 * DOMAIN.cell_widths_m[2]
        self.assertAlmostEqual(
            float(fall_speed),
            drop_ice.compute_fall_speed(float(densities_kg_per_m3[100]) * 1e-4),
        )
        ## crystals of thin clouds fall at some tens of centimetres per second
        self.assertGreater(fall_speed, 0.3)
        self.assertLess(fall_speed, 1.0)
        ## the cloud loses ice, but stays as warm as it was
        heating_per_ice_k = condense_water.compute_heating_per_water(230.0)
        numpy.testing.assert_allclose(
            potential_temperature_rates * atmosphere.temperature_ratio,
            -heating_per_ice_k * water_rates,
        )

    def test_droplets_do_not_fall(
        self,
    ) -> None:
        _, potential_temperature_rates, water_rates = compute_rates(
            cloud_index=20,
            cloud_water_kg_per_kg=1e-3,
        )
        numpy.testing.assert_array_equal(water_rates, 0.0)
        numpy.testing.assert_array_equal(potential_temperature_rates, 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
