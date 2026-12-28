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
    drive_air,
    make_atmospheres,
    move_air,
    show_grown_clouds,
)
from cloud_renderer.air_types import AirState
from cloud_renderer.make_atmospheres import Atmosphere

##
## === HELPERS
##

CELL_WIDTH: float = 100.0
NUM_CELLS_X: int = 48
NUM_CELLS_Z: int = 36


def make_atmosphere() -> Atmosphere:
    return cloud_conditions.make_atmosphere(
        cloud_conditions.HEAPS,
        num_cells_z=NUM_CELLS_Z,
        cell_width=CELL_WIDTH,
    )


def start_air(
    atmosphere: Atmosphere,
) -> AirState:
    """Start a slice of air that is one cell deep, which is quick to follow."""
    return cloud_conditions.start_uneven_air(
        cloud_conditions.HEAPS,
        atmosphere=atmosphere,
        num_cells_x=NUM_CELLS_X,
        num_cells_y=1,
    )


##
## === TEST SUITE
##


class TestDriveAir(unittest.TestCase):

    def test_ground_adds_the_power_it_is_given(
        self,
    ) -> None:
        atmosphere = make_atmosphere()
        state = start_air(atmosphere).convert_to(numpy.float64)
        ## a recovery this slow leaves only the ground
        drive = dataclasses.replace(
            cloud_conditions.make_drive(cloud_conditions.HEAPS, atmosphere=atmosphere),
            recovery_time=1e15,
        )
        heated_state = drive_air.apply_drive(
            state,
            drive=drive,
            atmosphere=atmosphere,
            time_step=10.0,
        )
        temperature = atmosphere.theta[0] * atmosphere.exner[0]
        layer_mass = CELL_WIDTH * atmosphere.pressure[0] / (make_atmospheres.GAS_CONSTANT * temperature)
        theta_changes = heated_state.liquid_theta - state.liquid_theta
        water_changes = heated_state.total_water - state.total_water
        added_heat = theta_changes[
            :,
            :,
            0,
        ] * atmosphere.exner[0] * make_atmospheres.HEAT_CAPACITY * layer_mass
        added_water = water_changes[:, :, 0] * condense_water.LATENT_HEAT * layer_mass
        numpy.testing.assert_allclose(added_heat, 10.0 * drive.ground_heating, rtol=1e-6)
        numpy.testing.assert_allclose(added_water, 10.0 * drive.ground_evaporation, rtol=1e-6)
        numpy.testing.assert_allclose(theta_changes[:, :, 1:], 0.0, atol=1e-9)

    def test_pull_moves_layer_means_and_keeps_differences(
        self,
    ) -> None:
        atmosphere = make_atmosphere()
        state = start_air(atmosphere).convert_to(numpy.float64)
        warm_state = dataclasses.replace(state, liquid_theta=state.liquid_theta + 2.0)
        drive = dataclasses.replace(
            cloud_conditions.make_drive(cloud_conditions.HEAPS, atmosphere=atmosphere),
            ground_heating=0.0,
            ground_evaporation=0.0,
        )
        pulled_state = drive_air.apply_drive(
            warm_state,
            drive=drive,
            atmosphere=atmosphere,
            time_step=drive.recovery_time,
        )
        excess_before = numpy.mean(warm_state.liquid_theta, axis=(0, 1)) - atmosphere.theta
        excess_after = numpy.mean(pulled_state.liquid_theta, axis=(0, 1)) - atmosphere.theta
        numpy.testing.assert_allclose(excess_after, numpy.exp(-1.0) * excess_before, rtol=1e-9)
        numpy.testing.assert_allclose(
            numpy.ptp(pulled_state.liquid_theta, axis=(0, 1)),
            numpy.ptp(warm_state.liquid_theta, axis=(0, 1)),
            atol=1e-9,
        )

    def test_heated_ground_makes_clouds_without_a_bubble(
        self,
    ) -> None:
        atmosphere = make_atmosphere()
        drive = cloud_conditions.make_drive(cloud_conditions.HEAPS, atmosphere=atmosphere)
        cloudy_times = []
        for active_drive in (None, drive):
            state = start_air(atmosphere)
            num_cloudy_times = 0
            for end_time in numpy.arange(600.0, 7201.0, 600.0):
                state = move_air.advance_until(
                    state,
                    atmosphere=atmosphere,
                    end_time=float(end_time),
                    drive=active_drive,
                )
                cloud_water = condense_water.compute_cloud_water(
                    liquid_theta=state.liquid_theta,
                    total_water=state.total_water,
                    atmosphere=atmosphere,
                )
                is_cloudy = float(numpy.max(cloud_water)) > show_grown_clouds.MIN_CLOUD_WATER
                ## the uneven start can make a wisp early on, so count the second hour only
                if is_cloudy and end_time > 3600.0:
                    num_cloudy_times += 1
            cloudy_times.append(num_cloudy_times)
        self.assertEqual(cloudy_times[0], 0)
        self.assertGreaterEqual(cloudy_times[1], 4)

    def test_recovery_time_must_be_positive(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "recovery_time"):
            cloud_conditions.make_drive(
                dataclasses.replace(cloud_conditions.HEAPS, recovery_time=0.0),
                atmosphere=make_atmosphere(),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
