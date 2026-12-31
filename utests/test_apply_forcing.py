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
    apply_forcing,
    condense_water,
    condition_types,
    generate_atmospheres,
    move_air,
    prepare_air,
    show_grown_clouds,
)
from cloud_renderer.air_types import FlowFields
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === HELPERS
##

## one cell deep, which is quick to follow
DOMAIN: Domain = Domain(
    extents_m=(4800.0, 100.0, 3600.0),
    num_cells=(48, 1, 36),
)


def generate_atmosphere() -> Atmosphere:
    return prepare_air.generate_atmosphere(
        condition_types.CUMULUS_MEDIOCRIS,
        domain=DOMAIN,
    )


def generate_perturbed_air(
    atmosphere: Atmosphere,
) -> FlowFields:
    return prepare_air.generate_perturbed_air(
        condition_types.CUMULUS_MEDIOCRIS,
        atmosphere=atmosphere,
    )


##
## === TEST SUITE
##


class TestApplyForcing(unittest.TestCase):

    def test_ground_adds_the_power_it_is_given(
        self,
    ) -> None:
        atmosphere = generate_atmosphere()
        flow_fields = generate_perturbed_air(atmosphere).convert_to(numpy.float64)
        ## a relaxation this slow leaves only the ground
        forcing = dataclasses.replace(
            prepare_air.create_forcing(condition_types.CUMULUS_MEDIOCRIS, atmosphere=atmosphere),
            relaxation_time_s=1e15,
        )
        heated_flow_fields = apply_forcing.apply_forcing(
            flow_fields,
            forcing=forcing,
            atmosphere=atmosphere,
            time_step_s=10.0,
        )
        temperature_k = atmosphere.potential_temperature_k[0] * atmosphere.temperature_ratio[0]
        layer_mass = DOMAIN.cell_widths_m[2] * atmosphere.pressure_pa[0] / (
            generate_atmospheres.GAS_CONSTANT_J_PER_KG_K * temperature_k
        )
        potential_temperature_changes_k = (
            heated_flow_fields.liquid_potential_temperature_k - flow_fields.liquid_potential_temperature_k
        )
        water_changes = heated_flow_fields.total_water_kg_per_kg - flow_fields.total_water_kg_per_kg
        added_heat = potential_temperature_changes_k[
            :,
            :,
            0,
        ] * atmosphere.temperature_ratio[0] * generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K * layer_mass
        added_water = water_changes[:, :, 0] * condense_water.EVAPORATION_HEAT_J_PER_KG * layer_mass
        numpy.testing.assert_allclose(added_heat, 10.0 * forcing.ground_heating_w_per_m2, rtol=1e-6)
        numpy.testing.assert_allclose(added_water, 10.0 * forcing.ground_evaporation_w_per_m2, rtol=1e-6)
        numpy.testing.assert_allclose(potential_temperature_changes_k[:, :, 1:], 0.0, atol=1e-9)

    def test_relaxation_moves_layer_averages_and_keeps_differences(
        self,
    ) -> None:
        atmosphere = generate_atmosphere()
        flow_fields = generate_perturbed_air(atmosphere).convert_to(numpy.float64)
        warm_flow_fields = dataclasses.replace(
            flow_fields,
            liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k + 2.0,
        )
        forcing = dataclasses.replace(
            prepare_air.create_forcing(condition_types.CUMULUS_MEDIOCRIS, atmosphere=atmosphere),
            ground_heating_w_per_m2=0.0,
            ground_evaporation_w_per_m2=0.0,
        )
        relaxed_flow_fields = apply_forcing.apply_forcing(
            warm_flow_fields,
            forcing=forcing,
            atmosphere=atmosphere,
            time_step_s=forcing.relaxation_time_s,
        )
        excess_before = numpy.mean(
            warm_flow_fields.liquid_potential_temperature_k,
            axis=(0, 1),
        ) - atmosphere.potential_temperature_k
        excess_after = numpy.mean(
            relaxed_flow_fields.liquid_potential_temperature_k,
            axis=(0, 1),
        ) - atmosphere.potential_temperature_k
        numpy.testing.assert_allclose(excess_after, numpy.exp(-1.0) * excess_before, rtol=1e-9)
        numpy.testing.assert_allclose(
            numpy.ptp(relaxed_flow_fields.liquid_potential_temperature_k, axis=(0, 1)),
            numpy.ptp(warm_flow_fields.liquid_potential_temperature_k, axis=(0, 1)),
            atol=1e-9,
        )

    def test_heated_ground_makes_clouds_without_a_bubble(
        self,
    ) -> None:
        atmosphere = generate_atmosphere()
        forcing = prepare_air.create_forcing(condition_types.CUMULUS_MEDIOCRIS, atmosphere=atmosphere)
        cloudy_times = []
        for active_forcing in (None, forcing):
            flow_fields = generate_perturbed_air(atmosphere)
            num_cloudy_times = 0
            for end_time_s in numpy.arange(600.0, 7201.0, 600.0):
                flow_fields = move_air.advance_until(
                    flow_fields,
                    atmosphere=atmosphere,
                    end_time_s=float(end_time_s),
                    forcing=active_forcing,
                )
                cloud_water_kg_per_kg = condense_water.compute_cloud_water(
                    liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
                    total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
                    atmosphere=atmosphere,
                )
                is_cloudy = float(
                    numpy.max(cloud_water_kg_per_kg),
                ) > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
                ## the perturbations at the start can make a wisp early on, so count the second hour only
                if is_cloudy and end_time_s > 3600.0:
                    num_cloudy_times += 1
            cloudy_times.append(num_cloudy_times)
        self.assertEqual(cloudy_times[0], 0)
        self.assertGreaterEqual(cloudy_times[1], 4)

    def test_relaxation_time_must_be_positive(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "relaxation_time_s"):
            prepare_air.create_forcing(
                dataclasses.replace(condition_types.CUMULUS_MEDIOCRIS, relaxation_time_s=0.0),
                atmosphere=generate_atmosphere(),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
