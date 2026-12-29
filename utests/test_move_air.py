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
    carry_fields,
    cloud_conditions,
    drive_air,
    make_atmospheres,
    move_air,
    remove_divergence,
    start_bubbles,
)
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.make_atmospheres import Atmosphere

##
## === HELPERS
##

CELL_WIDTHS: Vector = (100.0, 80.0, 50.0)


def make_random_velocity(
    num_cells: tuple[int, int, int],
) -> Velocity:
    """Make a flow without any pattern, that still stops at the ground and at the lid."""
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
) -> tuple[Atmosphere, AirState, AirState]:
    """Let a bubble rise for five minutes; return the air before and after."""
    atmosphere = make_atmospheres.make_atmosphere(
        make_atmospheres.FAIR_WEATHER,
        domain=Domain(
            extents=(2000.0, 100.0 * num_cells_y, 2400.0),
            num_cells=(20, num_cells_y, 24),
        ),
    )
    start_state = start_bubbles.start_bubble(
        start_bubbles.Bubble(
            center_height=500.0,
            radius=450.0,
            extra_theta=1.0,
            extra_water=1.5e-3,
        ),
        atmosphere=atmosphere,
    )
    end_state = move_air.advance_until(
        start_state,
        atmosphere=atmosphere,
        end_time=300.0,
    )
    return atmosphere, start_state, end_state


##
## === TEST SUITE
##


class TestMoveAir(unittest.TestCase):

    def test_divergence_is_removed(
        self,
    ) -> None:
        for num_cells in [(8, 1, 6), (8, 10, 6), (7, 9, 5)]:
            velocity = remove_divergence.remove_divergence(
                make_random_velocity(num_cells),
                cell_widths=CELL_WIDTHS,
            )
            numpy.testing.assert_allclose(velocity.compute_divergence(CELL_WIDTHS), 0.0, atol=1e-15)
            numpy.testing.assert_array_equal(velocity.z_faces[:, :, [0, -1]], 0.0)

    def test_even_field_stays_even(
        self,
    ) -> None:
        velocity = remove_divergence.remove_divergence(
            make_random_velocity((8, 10, 6)),
            cell_widths=CELL_WIDTHS,
        )
        rates = carry_fields.compute_carrying_rates(
            values=numpy.full((8, 10, 6), 3.0),
            face_velocities_x=velocity.x_faces,
            face_velocities_y=velocity.y_faces,
            face_velocities_z=velocity.z_faces,
            cell_widths=CELL_WIDTHS,
        )
        numpy.testing.assert_allclose(rates, 0.0, atol=1e-14)

    def test_still_air_stays_still(
        self,
    ) -> None:
        atmosphere = make_atmospheres.make_atmosphere(
            make_atmospheres.FAIR_WEATHER,
            domain=Domain(
                extents=(800.0, 800.0, 2400.0),
                num_cells=(8, 8, 24),
            ),
        )
        state = start_bubbles.start_bubble(
            start_bubbles.Bubble(
                center_height=500.0,
                radius=450.0,
                extra_theta=0.0,
                extra_water=0.0,
            ),
            atmosphere=atmosphere,
        )
        end_state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=60.0,
        )
        self.assertLess(max(end_state.velocity.max_speeds), 1e-10)

    def test_bobbing_air_does_not_speed_up(
        self,
    ) -> None:
        """Steps that are too long add energy to air that bobs up and down; with 20 s this doubles its speed."""
        fair_atmosphere = make_atmospheres.make_atmosphere(
            make_atmospheres.FAIR_WEATHER,
            domain=Domain(
                extents=(800.0, 100.0, 1600.0),
                num_cells=(8, 1, 16),
            ),
        )
        ## as stable as the air of any type of cloud is below its lid, but all the way from the ground
        atmosphere = dataclasses.replace(
            fair_atmosphere,
            theta=300.0 + cloud_conditions.SMALL_PUFFS.theta_gradient * fair_atmosphere.heights,
        )
        num_cells = (8, 1, 16)
        wave_x = numpy.cos(2.0 * numpy.pi * numpy.arange(8) / 8)
        wave_z = numpy.sin(numpy.pi * (numpy.arange(16) + 0.5) / 16)
        ## so weak a wave barely loses speed to the grid, which would hide the effect
        warm_wave = 1e-5 * wave_x[:, None, None] * wave_z
        state = AirState(
            velocity=Velocity(
                x_faces=numpy.zeros(num_cells),
                y_faces=numpy.zeros(num_cells),
                z_faces=numpy.zeros((8, 1, 17)),
            ),
            liquid_theta=atmosphere.theta + warm_wave,
            total_water=numpy.zeros(num_cells),
            time=0.0,
        )
        top_speeds: list[float] = []
        for _ in range(4):
            top_speed = 0.0
            for _ in range(360):
                state = move_air.advance_air(
                    state,
                    atmosphere=atmosphere,
                    time_step=move_air.MAX_TIME_STEP,
                )
                top_speed = max(top_speed, *state.velocity.max_speeds)
            top_speeds.append(top_speed)
        self.assertLess(top_speeds[-1], 1.2 * top_speeds[0])

    def test_bubble_rises_and_conserves_water_and_heat(
        self,
    ) -> None:
        for num_cells_y in [1, 20]:
            _, start_state, end_state = grow_small_bubble(num_cells_y)
            self.assertEqual(end_state.time, 300.0)
            self.assertGreater(float(numpy.max(end_state.velocity.z_faces)), 1.0)
            water_ratio = float(numpy.sum(end_state.total_water) / numpy.sum(start_state.total_water))
            heat_ratio = float(numpy.sum(end_state.liquid_theta) / numpy.sum(start_state.liquid_theta))
            self.assertAlmostEqual(water_ratio, 1.0, places=12)
            self.assertAlmostEqual(heat_ratio, 1.0, places=12)

    def test_32_bit_numbers_stay_32_bit_and_give_the_same_air(
        self,
    ) -> None:
        atmosphere, start_state, precise_state = grow_small_bubble(20)
        drive = cloud_conditions.make_drive(cloud_conditions.HEAPS, atmosphere=atmosphere)
        rounded_state = move_air.advance_until(
            start_state.convert_to(numpy.float32),
            atmosphere=atmosphere,
            end_time=300.0,
        )
        driven_state = drive_air.apply_drive(
            rounded_state,
            drive=drive,
            atmosphere=atmosphere,
            time_step=10.0,
        )
        for state in [rounded_state, driven_state]:
            for values in [
                    state.velocity.x_faces,
                    state.velocity.y_faces,
                    state.velocity.z_faces,
                    state.liquid_theta,
                    state.total_water,
            ]:
                self.assertEqual(values.dtype, numpy.float32)
        ## the air rises at 4 m/s
        numpy.testing.assert_allclose(
            rounded_state.velocity.z_faces,
            precise_state.velocity.z_faces,
            atol=5e-3,
        )
        numpy.testing.assert_allclose(
            rounded_state.liquid_theta,
            precise_state.liquid_theta,
            atol=1e-3,
        )

    def test_time_step_follows_the_axis_with_the_most_cells_to_cross(
        self,
    ) -> None:
        """Air at 10 m/s crosses 100 m in 10 s, but air at 8 m/s crosses 50 m sooner."""
        still_faces = numpy.zeros((2, 2, 2))
        state = AirState(
            velocity=Velocity(
                x_faces=still_faces + 10.0,
                y_faces=still_faces,
                z_faces=numpy.full((2, 2, 3), -8.0),
            ),
            liquid_theta=still_faces,
            total_water=still_faces,
            time=0.0,
        )
        time_step = move_air.compute_time_step(state, cell_widths=(100.0, 1.0, 50.0))
        self.assertAlmostEqual(time_step, move_air.COURANT_NUMBER * 50.0 / 8.0)

    def test_round_bubble_looks_the_same_from_both_sides(
        self,
    ) -> None:
        _, _, end_state = grow_small_bubble(20)
        numpy.testing.assert_allclose(
            end_state.total_water,
            end_state.total_water.swapaxes(0, 1),
            rtol=1e-10,
        )
        numpy.testing.assert_allclose(
            end_state.total_water,
            end_state.total_water[::-1],
            rtol=1e-10,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
