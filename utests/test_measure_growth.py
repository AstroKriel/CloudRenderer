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
    measure_growth,
    prepare_air,
)
from cloud_renderer.domain_types import Domain
from cloud_renderer.measure_growth import GrowthTimes
from cloud_renderer.simulate_clouds import CloudFrame, SimulationSettings

##
## === HELPERS
##

DOMAIN: Domain = Domain(
    extents_m=(400.0, 400.0, 12_800.0),
    num_cells=(1, 1, 32),
)


def time_growth(
    *,
    seconds_per_frame: float,
    growing_time_s: float,
) -> GrowthTimes:
    """Let frames that are 10 s of cloud time apart arrive at a steady rate; the settings ask for 60 times real time."""
    growth_times = GrowthTimes(SimulationSettings(domain=DOMAIN))
    for frame_index in range(3):
        growth_times.add_frame(
            CloudFrame(
                sim_time_s=10.0 * frame_index,
                cloud_water_kg_per_kg=numpy.zeros(DOMAIN.num_cells),
                atmosphere=prepare_air.generate_atmosphere(condition_types.CUMULUS_MEDIOCRIS, domain=DOMAIN),
                cloud_conditions=condition_types.CUMULUS_MEDIOCRIS,
                is_changing=False,
                growing_time_s=growing_time_s,
            ),
            arrival_s=seconds_per_frame * frame_index,
        )
    return growth_times


##
## === TEST SUITE
##


class TestGrowthTimes(unittest.TestCase):

    def test_nothing_is_described_before_there_are_frames(
        self,
    ) -> None:
        self.assertEqual(GrowthTimes(SimulationSettings()).describe(drawing_time_s=0.1), {})

    def test_slowest_part_holds_the_clouds_back(
        self,
    ) -> None:
        growth_times = time_growth(
            seconds_per_frame=0.5,
            growing_time_s=0.4,
        )
        for drawing_time_s, limit_text in ((0.1, "simulation"), (0.5, "rendering")):
            self.assertEqual(
                growth_times.describe(drawing_time_s=drawing_time_s),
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
        growth_times = time_growth(
            seconds_per_frame=1.0 / 6.0,
            growing_time_s=0.1,
        )
        self.assertEqual(
            growth_times.describe(drawing_time_s=0.05)["limited by"],
            "nothing (target speed reached)",
        )

    def test_size_is_described(
        self,
    ) -> None:
        self.assertEqual(
            measure_growth.describe_size(SimulationSettings(domain=DOMAIN)),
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
