## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import (
    advect_fields,
    apply_forcing,
    condition_types,
    generate_atmospheres,
    generate_bubbles,
    move_air,
    prepare_air,
    remove_divergence,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere, DensityProfile

##
## === HELPERS
##

CELL_WIDTHS: Vector = (100.0, 80.0, 50.0)


def generate_thinning_densities(
    num_layers: int,
) -> DensityProfile:
    """Let the density halve every three layers, which is far quicker than in real air."""
    return generate_atmospheres.compute_density_profile(0.5**(numpy.arange(num_layers) / 3.0))


def generate_random_velocity(
    num_cells: tuple[int, int, int],
) -> Velocity:
    """Generate a flow without any pattern, that still stops at the ground and at the top."""
    random_generator = numpy.random.default_rng(1)
    z_faces = random_generator.normal(size=(num_cells[0], num_cells[1], num_cells[2] + 1))
    z_faces[:, :, 0] = 0.0
    z_faces[:, :, -1] = 0.0
    return Velocity(
        x_faces=random_generator.normal(size=num_cells),
        y_faces=random_generator.normal(size=num_cells),
        z_faces=z_faces,
    )


def grow_small_bubble(
    num_cells_y: int,
) -> tuple[Atmosphere, FlowFields, FlowFields]:
    """Let a bubble rise for five minutes; return the air before and after."""
    atmosphere = generate_atmospheres.generate_atmosphere(
        generate_atmospheres.FAIR_WEATHER,
        domain=Domain(
            extents_m=(2000.0, 100.0 * num_cells_y, 2400.0),
            num_cells=(20, num_cells_y, 24),
        ),
    )
    initial_flow_fields = generate_bubbles.generate_bubble_in_still_air(
        generate_bubbles.Bubble(
            center_height_m=500.0,
            radius_m=450.0,
            excess_potential_temperature_k=1.0,
            excess_water_kg_per_kg=1.5e-3,
        ),
        atmosphere=atmosphere,
    )
    final_flow_fields = move_air.advance_until(
        initial_flow_fields,
        atmosphere=atmosphere,
        end_time_s=300.0,
    )
    return atmosphere, initial_flow_fields, final_flow_fields


##
## === TEST SUITE
##


class TestMoveAir(unittest.TestCase):

    def test_divergence_is_removed(
        self,
    ) -> None:
        for num_cells in [(8, 1, 6), (8, 10, 6), (7, 9, 5)]:
            density_profile = generate_thinning_densities(num_cells[2])
            velocity_m_per_s = remove_divergence.remove_divergence(
                generate_random_velocity(num_cells),
                cell_widths_m=CELL_WIDTHS,
                density_profile=density_profile,
            )
            divergence = velocity_m_per_s.compute_divergence(CELL_WIDTHS, density_profile=density_profile)
            numpy.testing.assert_allclose(divergence, 0.0, atol=1e-15)
            numpy.testing.assert_array_equal(velocity_m_per_s.z_faces[:, :, [0, -1]], 0.0)

    def test_even_field_stays_even(
        self,
    ) -> None:
        density_profile = generate_thinning_densities(6)
        velocity_m_per_s = remove_divergence.remove_divergence(
            generate_random_velocity((8, 10, 6)),
            cell_widths_m=CELL_WIDTHS,
            density_profile=density_profile,
        )
        rates = advect_fields.compute_advection_rates(
            values=numpy.full((8, 10, 6), 3.0),
            face_velocities_x=velocity_m_per_s.x_faces,
            face_velocities_y=velocity_m_per_s.y_faces,
            face_velocities_z=velocity_m_per_s.z_faces,
            cell_widths_m=CELL_WIDTHS,
            density_profile=density_profile,
        )
        numpy.testing.assert_allclose(rates, 0.0, atol=1e-14)

    def test_still_air_stays_still(
        self,
    ) -> None:
        atmosphere = generate_atmospheres.generate_atmosphere(
            generate_atmospheres.FAIR_WEATHER,
            domain=Domain(
                extents_m=(800.0, 800.0, 2400.0),
                num_cells=(8, 8, 24),
            ),
        )
        flow_fields = generate_bubbles.generate_bubble_in_still_air(
            generate_bubbles.Bubble(
                center_height_m=500.0,
                radius_m=450.0,
                excess_potential_temperature_k=0.0,
                excess_water_kg_per_kg=0.0,
            ),
            atmosphere=atmosphere,
        )
        final_flow_fields = move_air.advance_until(
            flow_fields,
            atmosphere=atmosphere,
            end_time_s=60.0,
        )
        self.assertLess(max(final_flow_fields.velocity_m_per_s.max_speeds), 1e-10)

    def test_bobbing_air_does_not_speed_up(
        self,
    ) -> None:
        """Steps that are too long add energy to air that bobs up and down; with 20 s this doubles its speed."""
        fair_atmosphere = generate_atmospheres.generate_atmosphere(
            generate_atmospheres.FAIR_WEATHER,
            domain=Domain(
                extents_m=(800.0, 100.0, 1600.0),
                num_cells=(8, 1, 16),
            ),
        )
        ## as stable as the air of any type of cloud is below the tropopause, but all the way from the ground
        atmosphere = dataclasses.replace(
            fair_atmosphere,
            potential_temperature_k=300.0 +
            condition_types.CUMULUS_HUMILIS.potential_temperature_gradient_k_per_m *
            fair_atmosphere.heights_m,
        )
        num_cells = (8, 1, 16)
        wave_x = numpy.cos(2.0 * numpy.pi * numpy.arange(8) / 8)
        wave_z = numpy.sin(numpy.pi * (numpy.arange(16) + 0.5) / 16)
        ## so weak a wave barely loses speed to the grid, which would hide the effect
        warm_wave = 1e-5 * wave_x[:, None, None] * wave_z
        flow_fields = FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=numpy.zeros(num_cells),
                y_faces=numpy.zeros(num_cells),
                z_faces=numpy.zeros((8, 1, 17)),
            ),
            liquid_potential_temperature_k=atmosphere.potential_temperature_k + warm_wave,
            total_water_kg_per_kg=numpy.zeros(num_cells),
            sim_time_s=0.0,
        )
        top_speeds: list[float] = []
        for _ in range(4):
            top_speed = 0.0
            for _ in range(360):
                flow_fields = move_air.advance_air(
                    flow_fields,
                    atmosphere=atmosphere,
                    time_step_s=move_air.MAX_TIME_STEP_S,
                )
                top_speed = max(top_speed, *flow_fields.velocity_m_per_s.max_speeds)
            top_speeds.append(top_speed)
        self.assertLess(top_speeds[-1], 1.2 * top_speeds[0])

    def test_bubble_rises_and_conserves_water_and_heat(
        self,
    ) -> None:
        for num_cells_y in [1, 20]:
            atmosphere, initial_flow_fields, final_flow_fields = grow_small_bubble(num_cells_y)
            densities_kg_per_m3 = atmosphere.densities_kg_per_m3
            self.assertEqual(final_flow_fields.sim_time_s, 300.0)
            self.assertGreater(float(numpy.max(final_flow_fields.velocity_m_per_s.z_faces)), 1.0)
            water_ratio = float(
                numpy.sum(densities_kg_per_m3 * final_flow_fields.total_water_kg_per_kg) /
                numpy.sum(densities_kg_per_m3 * initial_flow_fields.total_water_kg_per_kg),
            )
            heat_ratio = float(
                numpy.sum(densities_kg_per_m3 * final_flow_fields.liquid_potential_temperature_k) /
                numpy.sum(densities_kg_per_m3 * initial_flow_fields.liquid_potential_temperature_k),
            )
            self.assertAlmostEqual(water_ratio, 1.0, places=12)
            self.assertAlmostEqual(heat_ratio, 1.0, places=12)

    def test_32_bit_numbers_stay_32_bit_and_give_the_same_air(
        self,
    ) -> None:
        atmosphere, initial_flow_fields, precise_flow_fields = grow_small_bubble(20)
        forcing = prepare_air.create_forcing(condition_types.CUMULUS_MEDIOCRIS, atmosphere=atmosphere)
        rounded_flow_fields = move_air.advance_until(
            initial_flow_fields.convert_to(numpy.float32),
            atmosphere=atmosphere,
            end_time_s=300.0,
        )
        forced_flow_fields = apply_forcing.apply_forcing(
            rounded_flow_fields,
            forcing=forcing,
            atmosphere=atmosphere,
            time_step_s=10.0,
        )
        for flow_fields in [rounded_flow_fields, forced_flow_fields]:
            for values in [
                    flow_fields.velocity_m_per_s.x_faces,
                    flow_fields.velocity_m_per_s.y_faces,
                    flow_fields.velocity_m_per_s.z_faces,
                    flow_fields.liquid_potential_temperature_k,
                    flow_fields.total_water_kg_per_kg,
            ]:
                self.assertEqual(values.dtype, numpy.float32)
        ## the air rises at 4 m/s
        numpy.testing.assert_allclose(
            rounded_flow_fields.velocity_m_per_s.z_faces,
            precise_flow_fields.velocity_m_per_s.z_faces,
            atol=5e-3,
        )
        numpy.testing.assert_allclose(
            rounded_flow_fields.liquid_potential_temperature_k,
            precise_flow_fields.liquid_potential_temperature_k,
            atol=1e-3,
        )

    def test_time_step_follows_the_axis_with_the_most_cells_to_cross(
        self,
    ) -> None:
        """Air at 10 m/s crosses 100 m in 10 s, but air at 8 m/s crosses 50 m sooner."""
        still_faces = numpy.zeros((2, 2, 2))
        flow_fields = FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=still_faces + 10.0,
                y_faces=still_faces,
                z_faces=numpy.full((2, 2, 3), -8.0),
            ),
            liquid_potential_temperature_k=still_faces,
            total_water_kg_per_kg=still_faces,
            sim_time_s=0.0,
        )
        time_step_s = move_air.compute_time_step(flow_fields, cell_widths_m=(100.0, 1.0, 50.0))
        self.assertAlmostEqual(time_step_s, move_air.COURANT_NUMBER * 50.0 / 8.0)

    def test_round_bubble_looks_the_same_from_both_sides(
        self,
    ) -> None:
        _, _, final_flow_fields = grow_small_bubble(20)
        numpy.testing.assert_allclose(
            final_flow_fields.total_water_kg_per_kg,
            final_flow_fields.total_water_kg_per_kg.swapaxes(0, 1),
            rtol=1e-10,
        )
        numpy.testing.assert_allclose(
            final_flow_fields.total_water_kg_per_kg,
            final_flow_fields.total_water_kg_per_kg[::-1],
            rtol=1e-10,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
