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
from cloud_renderer import cloud_conditions, show_grown_clouds
from cloud_renderer.change_weather import WeatherChanges
from cloud_renderer.domain_types import Domain
from cloud_renderer.grow_in_background import (
    BackgroundClouds,
    CloudFrame,
    GrowthPlan,
)

##
## === HELPERS
##

MAX_WAIT_S: float = 120.0


def wait_for_frame(
    clouds: BackgroundClouds,
) -> CloudFrame:
    stop_s = time.perf_counter() + MAX_WAIT_S
    while time.perf_counter() < stop_s:
        frame = clouds.take_frame()
        if frame is not None:
            return frame
        time.sleep(0.05)
    raise TimeoutError(f"no frame arrived within {MAX_WAIT_S:.0f} s.")


##
## === TEST SUITE
##


class TestBackgroundClouds(unittest.TestCase):

    def test_background_clouds_arrive_in_order(
        self,
    ) -> None:
        plan = GrowthPlan(
            domain=Domain(
                extents_m=(2400.0, 2400.0, 4200.0),
                num_cells=(16, 16, 28),
            ),
            frame_time_s=60.0,
            speed_up=1e6,
            playback_multiple=2.0,
        )
        with BackgroundClouds(cloud_conditions.HEAPS, plan=plan) as clouds:
            frames = [wait_for_frame(clouds) for _ in range(3)]
        numpy.testing.assert_allclose(numpy.diff([_frame.time_s for _frame in frames]), 120.0)
        self.assertEqual(frames[0].cloud_water_kg_per_kg.shape, (16, 16, 28))
        ## the first frame is the one where the first cloud appears
        self.assertGreater(
            float(numpy.max(frames[0].cloud_water_kg_per_kg)), show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
        )

    def test_clouds_carry_on_from_a_start_state(
        self,
    ) -> None:
        plan = GrowthPlan(
            domain=Domain(
                extents_m=(2400.0, 2400.0, 4200.0),
                num_cells=(16, 16, 28),
            ),
            speed_up=1e6,
        )
        conditions = cloud_conditions.HEAPS
        start_state = dataclasses.replace(
            cloud_conditions.start_air(
                conditions,
                atmosphere=cloud_conditions.make_atmosphere(conditions, domain=plan.domain),
            ),
            time_s=5000.0,
        )
        with BackgroundClouds(conditions, plan=plan, start_state=start_state) as clouds:
            frame = wait_for_frame(clouds)
        self.assertGreater(frame.time_s, 5000.0)

    def test_start_state_on_other_cells_is_rejected(
        self,
    ) -> None:
        conditions = cloud_conditions.HEAPS
        domain = Domain(
            extents_m=(2400.0, 2400.0, 4200.0),
            num_cells=(16, 16, 28),
        )
        start_state = cloud_conditions.start_air(
            conditions,
            atmosphere=cloud_conditions.make_atmosphere(conditions, domain=domain),
        )
        with self.assertRaisesRegex(ValueError, "`start_state`"):
            BackgroundClouds(conditions, plan=GrowthPlan(), start_state=start_state)

    def test_weather_changes_when_asked_to(
        self,
    ) -> None:
        plan = GrowthPlan(
            domain=Domain(
                extents_m=(2400.0, 2400.0, 4200.0),
                num_cells=(16, 16, 28),
            ),
            frame_time_s=60.0,
            speed_up=1e6,
            weather_changes=WeatherChanges(change_time_s=120.0),
        )
        with BackgroundClouds(cloud_conditions.HEAPS, plan=plan) as clouds:
            first_frame = wait_for_frame(clouds)
            clouds.request_conditions(cloud_conditions.TOWERS)
            frames = [wait_for_frame(clouds) for _ in range(12)]
            clouds.request_random()
            random_frames = [wait_for_frame(clouds) for _ in range(6)]
        self.assertEqual(first_frame.conditions, cloud_conditions.HEAPS)
        self.assertFalse(first_frame.is_changing)
        self.assertTrue(any(_frame.is_changing for _frame in frames))
        self.assertEqual(frames[-1].conditions, cloud_conditions.TOWERS)
        self.assertFalse(frames[-1].is_changing)
        ## the pictures need the air as it is by then
        numpy.testing.assert_allclose(
            frames[-1].atmosphere.theta_k,
            cloud_conditions.make_atmosphere(cloud_conditions.TOWERS, domain=plan.domain).theta_k,
        )
        self.assertNotEqual(random_frames[-1].conditions, cloud_conditions.TOWERS)

    def test_fast_forward_moves_frames_apart_without_rushing_them(
        self,
    ) -> None:
        plan = GrowthPlan(playback_multiple=4.0)
        self.assertEqual(plan.played_frame_time_s, 4.0 * plan.frame_time_s)
        self.assertEqual(plan.frame_wait_s, GrowthPlan().frame_wait_s)

    def test_standing_still_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`playback_multiple`"):
            GrowthPlan(playback_multiple=0.0)

    def test_failed_growth_is_reported(
        self,
    ) -> None:
        conditions = dataclasses.replace(cloud_conditions.HEAPS, surface_water_kg_per_kg=0.03)
        with BackgroundClouds(conditions, plan=GrowthPlan()) as clouds:
            with self.assertRaisesRegex(
                    RuntimeError,
                    r"^the clouds stopped growing\.\ncaused by: the mixed layer is already cloudy at the top;",
            ):
                wait_for_frame(clouds)

    def test_killed_growth_is_reported(
        self,
    ) -> None:
        with BackgroundClouds(cloud_conditions.HEAPS, plan=GrowthPlan()) as clouds:
            for process in multiprocessing.active_children():
                process.kill()
            with self.assertRaisesRegex(RuntimeError, "stopped growing without an error; the exit code is"):
                wait_for_frame(clouds)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
