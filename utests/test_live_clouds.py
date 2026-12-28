## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import time
import unittest

## third-party
import numpy

## local
from cloud_renderer import cloud_conditions, show_grown_clouds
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


class TestLiveClouds(unittest.TestCase):

    def test_sides_become_clear_and_middle_stays(
        self,
    ) -> None:
        cloud_water = numpy.full((20, 16, 4), 1e-3)
        rounded_water = show_grown_clouds.round_off_sides(cloud_water, num_edge_cells=4)
        for side_water in (
                rounded_water[0],
                rounded_water[-1],
                rounded_water[:, 0],
                rounded_water[:, -1],
        ):
            numpy.testing.assert_array_equal(side_water, 0.0)
        numpy.testing.assert_array_equal(rounded_water[4:-4, 4:-4], 1e-3)
        with self.assertRaisesRegex(ValueError, "num_edge_cells"):
            show_grown_clouds.round_off_sides(cloud_water, num_edge_cells=9)

    def test_background_clouds_arrive_in_order(
        self,
    ) -> None:
        plan = GrowthPlan(
            cell_width=150.0,
            num_cells_x=16,
            num_cells_z=28,
            frame_time=60.0,
            speed_up=1e6,
        )
        with BackgroundClouds(cloud_conditions.HEAPS, plan=plan) as clouds:
            frames = [wait_for_frame(clouds) for _ in range(3)]
        numpy.testing.assert_allclose(numpy.diff([_frame.time for _frame in frames]), plan.frame_time)
        self.assertEqual(frames[0].cloud_water.shape, (16, 16, 28))
        ## the first frame is the one where the first cloud appears
        self.assertGreater(float(numpy.max(frames[0].cloud_water)), show_grown_clouds.MIN_CLOUD_WATER)

    def test_failed_growth_is_reported(
        self,
    ) -> None:
        conditions = dataclasses.replace(cloud_conditions.HEAPS, surface_water=0.03)
        with BackgroundClouds(conditions, plan=GrowthPlan()) as clouds:
            with self.assertRaisesRegex(RuntimeError, "stopped growing"):
                wait_for_frame(clouds)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
