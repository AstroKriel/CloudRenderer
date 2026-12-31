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
    generate_atmospheres,
    generate_bubbles,
    move_air,
    shift_layers,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

NUM_CELLS: tuple[int, int, int] = (20, 3, 6)
CELL_WIDTH_M: float = 100.0

##
## === HELPERS
##


def start_windy_bubble(
    wind_m_per_s: float,
) -> tuple[Atmosphere, FlowFields]:
    """Put a warm bubble in air that all moves along x at the same speed."""
    atmosphere = generate_atmospheres.generate_atmosphere(
        generate_atmospheres.FAIR_WEATHER,
        domain=Domain(
            extents_m=(20 * CELL_WIDTH_M, CELL_WIDTH_M, 2400.0),
            num_cells=(20, 1, 24),
        ),
    )
    flow_fields = generate_bubbles.generate_bubble_in_still_air(
        generate_bubbles.Bubble(
            center_height_m=500.0,
            radius_m=450.0,
            excess_potential_temperature_k=1.0,
            excess_water_kg_per_kg=1.5e-3,
        ),
        atmosphere=atmosphere,
    )
    return atmosphere, dataclasses.replace(
        flow_fields,
        velocity_m_per_s=Velocity(
            x_faces=flow_fields.velocity_m_per_s.x_faces + wind_m_per_s,
            y_faces=flow_fields.velocity_m_per_s.y_faces,
            z_faces=flow_fields.velocity_m_per_s.z_faces,
        ),
    )


##
## === TEST SUITE
##


class TestShiftLayers(unittest.TestCase):

    def test_whole_cells_are_moved_exactly(
        self,
    ) -> None:
        values = numpy.random.default_rng(0).random(NUM_CELLS)
        distances = [0, 1, -1, 7, 25, -43]
        shifted_values = shift_layers.shift_layers(
            values,
            distances_in_cells=numpy.array(distances, dtype=numpy.float64),
        )
        for index_z, distance in enumerate(distances):
            numpy.testing.assert_array_equal(
                shifted_values[:, :, index_z],
                numpy.roll(values[:, :, index_z], distance, axis=0),
            )

    def test_parts_of_cells_keep_the_total_and_make_no_new_extremes(
        self,
    ) -> None:
        values = numpy.random.default_rng(0).random(NUM_CELLS)
        shifted_values = shift_layers.shift_layers(
            values,
            distances_in_cells=numpy.array([0.1, 0.5, 0.999, -0.3, 12.7, -8.01]),
        )
        numpy.testing.assert_allclose(
            numpy.sum(shifted_values, axis=0),
            numpy.sum(values, axis=0),
            rtol=1e-13,
        )
        self.assertTrue(numpy.all(numpy.max(shifted_values, axis=0) <= numpy.max(values, axis=0) + 1e-15))
        self.assertTrue(numpy.all(numpy.min(shifted_values, axis=0) >= numpy.min(values, axis=0) - 1e-15))

    def test_smooth_wave_keeps_its_shape(
        self,
    ) -> None:
        """Move a wave of 20 cells by 30.3 cells, in 101 shifts of 0.3; only its peaks get a little flatter."""

        def generate_wave(
            distance: float,
        ) -> numpy.ndarray:
            wave = numpy.sin(2.0 * numpy.pi * (numpy.arange(20) - distance) / 20.0)
            return numpy.broadcast_to(wave[:, None, None], (20, 1, 1)).copy()

        values = generate_wave(0.0)
        for _ in range(101):
            values = shift_layers.shift_layers(values, distances_in_cells=numpy.array([0.3]))
        numpy.testing.assert_allclose(values, generate_wave(30.3), atol=0.07)


class TestWindyAir(unittest.TestCase):

    def test_even_wind_only_moves_the_cloud(
        self,
    ) -> None:
        """At 20 m/s, air crosses 1 cell in a step of 5 s; the cloud grows as in still air, 60 cells further on."""
        final_flow_fields: list[FlowFields] = []
        for wind_m_per_s in [0.0, 20.0]:
            atmosphere, flow_fields = start_windy_bubble(wind_m_per_s)
            for _ in range(60):
                flow_fields = move_air.advance_air(
                    flow_fields,
                    atmosphere=atmosphere,
                    time_step_s=5.0,
                )
            final_flow_fields.append(flow_fields)
        still_flow_fields, windy_flow_fields = final_flow_fields
        self.assertGreater(float(numpy.max(still_flow_fields.velocity_m_per_s.z_faces)), 1.0)
        numpy.testing.assert_allclose(
            windy_flow_fields.velocity_m_per_s.z_faces,
            still_flow_fields.velocity_m_per_s.z_faces,
            atol=1e-9,
        )
        numpy.testing.assert_allclose(
            windy_flow_fields.total_water_kg_per_kg,
            still_flow_fields.total_water_kg_per_kg,
            atol=1e-12,
        )

    def test_even_wind_does_not_shorten_the_step(
        self,
    ) -> None:
        atmosphere, flow_fields = start_windy_bubble(50.0)
        self.assertEqual(
            move_air.compute_time_step(flow_fields, cell_widths_m=atmosphere.domain.cell_widths_m),
            move_air.MAX_TIME_STEP_S,
        )

    def test_layers_that_move_apart_shorten_the_step(
        self,
    ) -> None:
        atmosphere, flow_fields = start_windy_bubble(0.0)
        x_faces = flow_fields.velocity_m_per_s.x_faces.copy()
        x_faces[:, :, 12:] += 16.0
        flow_fields = dataclasses.replace(
            flow_fields,
            velocity_m_per_s=dataclasses.replace(flow_fields.velocity_m_per_s, x_faces=x_faces),
        )
        self.assertAlmostEqual(
            move_air.compute_time_step(flow_fields, cell_widths_m=atmosphere.domain.cell_widths_m),
            move_air.COURANT_NUMBER * CELL_WIDTH_M / 16.0,
        )

    def test_sheared_air_keeps_its_water_and_heat_and_piles_up_nowhere(
        self,
    ) -> None:
        atmosphere, flow_fields = start_windy_bubble(0.0)
        initial_flow_fields = dataclasses.replace(
            flow_fields,
            velocity_m_per_s=dataclasses.replace(
                flow_fields.velocity_m_per_s,
                x_faces=flow_fields.velocity_m_per_s.x_faces + 0.004 * atmosphere.heights_m,
            ),
        )
        final_flow_fields = move_air.advance_until(
            initial_flow_fields,
            atmosphere=atmosphere,
            end_time_s=300.0,
        )
        densities_kg_per_m3 = atmosphere.densities_kg_per_m3
        for start_values, end_values in [
            (initial_flow_fields.total_water_kg_per_kg, final_flow_fields.total_water_kg_per_kg),
            (
                initial_flow_fields.liquid_potential_temperature_k,
                final_flow_fields.liquid_potential_temperature_k,
            ),
        ]:
            ratio = float(
                numpy.sum(densities_kg_per_m3 * end_values) / numpy.sum(densities_kg_per_m3 * start_values),
            )
            self.assertAlmostEqual(ratio, 1.0, places=12)
        divergence = final_flow_fields.velocity_m_per_s.compute_divergence(
            atmosphere.domain.cell_widths_m,
            density_profile=generate_atmospheres.compute_density_profile(densities_kg_per_m3),
        )
        numpy.testing.assert_allclose(divergence, 0.0, atol=1e-14)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
