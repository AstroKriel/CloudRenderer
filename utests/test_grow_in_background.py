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
from cloud_renderer.domain_types import Domain
from cloud_renderer.grow_in_background import (
    BackgroundClouds,
    CloudFrame,
    GrowthPlan,
)

##
## === HELPERS
##

MAX_WAIT_SECONDS: float = 120.0


def wait_for_frame(
    clouds: BackgroundClouds,
) -> CloudFrame:
    stop_seconds = time.perf_counter() + MAX_WAIT_SECONDS
    while time.perf_counter() < stop_seconds:
        frame = clouds.take_frame()
        if frame is not None:
            return frame
        time.sleep(0.05)
    raise TimeoutError(f"no frame arrived within {MAX_WAIT_SECONDS:.0f} s.")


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
            frame_time_seconds=60.0,
            speed_up=1e6,
        )
        with BackgroundClouds(cloud_conditions.HEAPS, plan=plan) as clouds:
            frames = [wait_for_frame(clouds) for _ in range(3)]
        numpy.testing.assert_allclose(
            numpy.diff([_frame.time_seconds for _frame in frames]), plan.frame_time_seconds
        )
        self.assertEqual(frames[0].cloud_water_kg_per_kg.shape, (16, 16, 28))
        ## the first frame is the one where the first cloud appears
        self.assertGreater(
            float(numpy.max(frames[0].cloud_water_kg_per_kg)), show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
        )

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
