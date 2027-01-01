## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import multiprocessing
import time
import unittest

## third-party
import numpy

## local
from cloud_renderer import (
    condition_types,
    prepare_air,
    show_clouds,
    simulate_clouds,
)
from cloud_renderer.change_weather import WeatherPattern
from cloud_renderer.domain_types import Domain
from cloud_renderer.simulate_clouds import (
    CloudFrame,
    CloudSimulation,
    SimulationSettings,
)

##
## === HELPERS
##

MAX_WAIT_S: float = 120.0
SLOW_PICTURE_S: float = 2.0
MAX_CHANGING_FRAMES: int = 200


def wait_for_frame(
    cloud_simulation: CloudSimulation,
) -> CloudFrame:
    stop_s = time.perf_counter() + MAX_WAIT_S
    while time.perf_counter() < stop_s:
        cloud_frame = cloud_simulation.take_frame()
        if cloud_frame is not None:
            return cloud_frame
        time.sleep(0.05)
    raise TimeoutError(f"no frame arrived within {MAX_WAIT_S:.0f} s.")


##
## === TEST SUITE
##


class TestCloudSimulation(unittest.TestCase):

    def test_clouds_arrive_in_order(
        self,
    ) -> None:
        simulation_settings = SimulationSettings(
            domain=Domain(
                extents_m=(2400.0, 2400.0, 4200.0),
                num_cells=(16, 16, 28),
            ),
            frame_time_s=60.0,
            real_time_multiple=1e6,
            playback_multiple=2.0,
        )
        with CloudSimulation(
            condition_types.CUMULUS_MEDIOCRIS,
            simulation_settings=simulation_settings,
        ) as cloud_simulation:
            cloud_frames = [wait_for_frame(cloud_simulation)]
            ## a viewer that is slow to draw finds the frame that came next, and then a much later one
            time.sleep(SLOW_PICTURE_S)
            cloud_frames += [wait_for_frame(cloud_simulation) for _ in range(2)]
        num_frames_passed = numpy.diff([_cloud_frame.sim_time_s for _cloud_frame in cloud_frames]) / 120.0
        numpy.testing.assert_allclose(num_frames_passed, numpy.round(num_frames_passed))
        self.assertGreaterEqual(num_frames_passed[0], 1.0)
        self.assertGreater(num_frames_passed[1], 1.0)
        self.assertEqual(cloud_frames[0].cloud_water_kg_per_kg.shape, (16, 16, 28))
        ## the clear sky before the first cloud is shown too
        self.assertEqual(cloud_frames[0].sim_time_s, 120.0)
        self.assertLess(
            float(numpy.max(cloud_frames[0].cloud_water_kg_per_kg)),
            show_clouds.MIN_CLOUD_WATER_KG_PER_KG,
        )

    def test_weather_changes_when_asked_to(
        self,
    ) -> None:
        simulation_settings = SimulationSettings(
            domain=Domain(
                extents_m=(2400.0, 2400.0, 4200.0),
                num_cells=(16, 16, 28),
            ),
            frame_time_s=60.0,
            real_time_multiple=1e6,
            weather_pattern=WeatherPattern(change_time_s=1800.0),
        )
        with CloudSimulation(
            condition_types.CUMULUS_MEDIOCRIS,
            simulation_settings=simulation_settings,
        ) as cloud_simulation:
            first_frame = wait_for_frame(cloud_simulation)
            cloud_simulation.request_conditions(condition_types.CUMULUS_CONGESTUS)
            cloud_frames = [first_frame]
            while len(cloud_frames) < MAX_CHANGING_FRAMES:
                cloud_frames.append(wait_for_frame(cloud_simulation))
                has_changed = cloud_frames[-1].cloud_conditions == condition_types.CUMULUS_CONGESTUS
                if has_changed and not cloud_frames[-1].is_changing:
                    break
            cloud_simulation.request_random_weather()
            random_frames = [wait_for_frame(cloud_simulation) for _ in range(6)]
        self.assertEqual(first_frame.cloud_conditions, condition_types.CUMULUS_MEDIOCRIS)
        self.assertFalse(first_frame.is_changing)
        self.assertTrue(any(_cloud_frame.is_changing for _cloud_frame in cloud_frames))
        self.assertEqual(cloud_frames[-1].cloud_conditions, condition_types.CUMULUS_CONGESTUS)
        self.assertFalse(cloud_frames[-1].is_changing)
        ## the pictures need the air as it is by then
        numpy.testing.assert_allclose(
            cloud_frames[-1].atmosphere.potential_temperature_k,
            prepare_air.generate_atmosphere(
                condition_types.CUMULUS_CONGESTUS,
                domain=simulation_settings.domain,
            ).potential_temperature_k,
        )
        self.assertNotEqual(random_frames[-1].cloud_conditions, condition_types.CUMULUS_CONGESTUS)

    def test_fast_forward_moves_frames_apart_without_rushing_them(
        self,
    ) -> None:
        simulation_settings = SimulationSettings(playback_multiple=4.0)
        self.assertEqual(simulation_settings.played_frame_time_s, 4.0 * simulation_settings.frame_time_s)
        self.assertEqual(simulation_settings.frame_duration_s, SimulationSettings().frame_duration_s)

    def test_late_frames_are_simulated_together(
        self,
    ) -> None:
        simulation_settings = SimulationSettings(
            frame_time_s=3.0,
            real_time_multiple=30.0,
        )
        for simulation_cost_s, num_frames in (
            (0.0, 1),
            (0.09, 1),
            (0.15, 2),
            (10.0, 3),  # four would be longer than the longest step
        ):
            self.assertEqual(
                simulate_clouds.compute_num_frames_together(
                    simulation_settings,
                    simulation_cost_s=simulation_cost_s,
                ),
                num_frames,
            )
        self.assertEqual(
            simulate_clouds.compute_num_frames_together(
                SimulationSettings(frame_time_s=60.0),
                simulation_cost_s=10.0,
            ),
            1,
        )

    def test_standing_still_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`playback_multiple`"):
            SimulationSettings(playback_multiple=0.0)

    def test_failed_simulation_is_reported(
        self,
    ) -> None:
        cloud_conditions = dataclasses.replace(
            condition_types.CUMULUS_MEDIOCRIS,
            surface_water_kg_per_kg=0.03,
        )
        with CloudSimulation(cloud_conditions, simulation_settings=SimulationSettings()) as cloud_simulation:
            with self.assertRaisesRegex(
                RuntimeError,
                r"^the simulation stopped\.\ncaused by: the mixed layer is already cloudy at the top;",
            ):
                wait_for_frame(cloud_simulation)

    def test_killed_simulation_is_reported(
        self,
    ) -> None:
        with CloudSimulation(
            condition_types.CUMULUS_MEDIOCRIS,
            simulation_settings=SimulationSettings(),
        ) as cloud_simulation:
            for process in multiprocessing.active_children():
                process.kill()
            with self.assertRaisesRegex(
                RuntimeError,
                "simulation stopped without an error; the exit code is",
            ):
                wait_for_frame(cloud_simulation)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
