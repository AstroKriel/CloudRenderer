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
    condition_types,
    measure_cloud_frames,
    prepare_air,
)
from cloud_renderer.domain_types import Domain
from cloud_renderer.measure_cloud_frames import CloudFrameTimes
from cloud_renderer.simulate_clouds import CloudFrame, SimulationSettings

##
## === HELPERS
##

DOMAIN: Domain = Domain(
    extents_m=(400.0, 400.0, 12_800.0),
    num_cells=(1, 1, 32),
)


def time_cloud_frames(
    *,
    seconds_per_frame: float,
    simulation_cost_s: float,
) -> CloudFrameTimes:
    """Let frames that are 10 s of cloud time apart arrive at a steady rate; the settings ask for 60 times real time."""
    cloud_frame_times = CloudFrameTimes(SimulationSettings(domain=DOMAIN))
    for frame_index in range(3):
        cloud_frame_times.add_frame(
            CloudFrame(
                sim_time_s=10.0 * frame_index,
                cloud_water_kg_per_kg=numpy.zeros(DOMAIN.num_cells),
                atmosphere=prepare_air.generate_atmosphere(condition_types.CUMULUS_MEDIOCRIS, domain=DOMAIN),
                cloud_conditions=condition_types.CUMULUS_MEDIOCRIS,
                is_changing=False,
                simulation_cost_s=simulation_cost_s,
            ),
            arrival_s=seconds_per_frame * frame_index,
        )
    return cloud_frame_times


##
## === TEST SUITE
##


class TestCloudFrameTimes(unittest.TestCase):

    def test_nothing_is_described_before_there_are_frames(
        self,
    ) -> None:
        self.assertEqual(CloudFrameTimes(SimulationSettings()).describe(drawing_time_s=0.1), {})

    def test_slowest_part_holds_the_clouds_back(
        self,
    ) -> None:
        cloud_frame_times = time_cloud_frames(
            seconds_per_frame=0.5,
            simulation_cost_s=0.4,
        )
        for drawing_time_s, limit_text in ((0.1, "simulation"), (0.5, "rendering")):
            self.assertEqual(
                cloud_frame_times.describe(drawing_time_s=drawing_time_s),
                {
                    "simulation cost": "400 ms per frame",
                    "speed": "20x real time",
                    "target speed": "60x real time",
                    "limited by": limit_text,
                },
            )

    def test_clouds_at_the_pace_of_the_settings_keep_up(
        self,
    ) -> None:
        cloud_frame_times = time_cloud_frames(
            seconds_per_frame=1.0 / 6.0,
            simulation_cost_s=0.1,
        )
        self.assertEqual(
            cloud_frame_times.describe(drawing_time_s=0.05)["limited by"],
            "nothing (target speed reached)",
        )

    def test_size_is_described(
        self,
    ) -> None:
        self.assertEqual(
            measure_cloud_frames.describe_size(SimulationSettings(domain=DOMAIN)),
            {
                "simulated air": "400 x 400 m",
                "cell width": "400 m",
                "cells": "1 x 1 x 32",
            },
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
