## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

from unittest import mock

## third-party
import numpy
import pygame

## personal
from hlidskjalf.scene_types import OrbitalCamera

## local
from cloud_renderer import (
    condition_types,
    prepare_air,
    weather_viewer,
)
from cloud_renderer.domain_types import Domain
from cloud_renderer.simulate_clouds import CloudFrame, SimulationSettings
from cloud_renderer.weather_viewer import WeatherViewer

##
## === HELPERS
##


def create_viewer(
    cloud_simulation: mock.Mock,
) -> WeatherViewer:
    return WeatherViewer(
        mock.Mock(),
        cloud_simulation=cloud_simulation,
        simulation_settings=SimulationSettings(),
        create_scene_fn=mock.Mock(),
        orbital_camera=OrbitalCamera(
            target=(0.0, 0.0, 0.0),
            distance=1.0,
            azimuth=0.0,
            elevation=0.0,
            field_of_view=0.6,
            num_pixels_x=4,
            num_pixels_z=4,
        ),
        title="cumulus_congestus",
    )


def create_frame(
    *,
    is_changing: bool,
) -> CloudFrame:
    return CloudFrame(
        sim_time_s=0.0,
        cloud_water_kg_per_kg=numpy.zeros((1, 1, 32)),
        atmosphere=prepare_air.generate_atmosphere(
            condition_types.CUMULUS_HUMILIS,
            domain=Domain(
                extents_m=(400.0, 400.0, 12_800.0),
                num_cells=(1, 1, 32),
            ),
        ),
        cloud_conditions=condition_types.CUMULUS_HUMILIS,
        is_changing=is_changing,
        simulation_cost_s=0.1,
    )


##
## === TEST SUITE
##


class TestWeatherViewer(unittest.TestCase):

    def test_number_keys_ask_for_weather(
        self,
    ) -> None:
        cloud_simulation = mock.Mock()
        viewer = create_viewer(cloud_simulation)
        viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2))
        cloud_simulation.request_conditions.assert_called_once_with(condition_types.CUMULUS_MEDIOCRIS)
        cloud_simulation.request_random_weather.assert_not_called()
        viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_0))
        cloud_simulation.request_random_weather.assert_called_once_with()

    def test_escape_still_closes_the_window(
        self,
    ) -> None:
        cloud_simulation = mock.Mock()
        viewer = create_viewer(cloud_simulation)
        viewer.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        self.assertFalse(viewer.is_open)
        self.assertEqual(cloud_simulation.mock_calls, [])

    def test_title_says_which_weather_it_is(
        self,
    ) -> None:
        cloud_simulation = mock.Mock()
        viewer = create_viewer(cloud_simulation)
        with mock.patch.object(pygame.display, "set_caption") as set_caption:
            for is_changing in (True, True, False):
                cloud_simulation.take_frame.return_value = create_frame(is_changing=is_changing)
                viewer.update_scene()
        self.assertEqual(
            [_call.args[0] for _call in set_caption.call_args_list],
            ["changing to cumulus humilis", "cumulus humilis"],
        )

    def test_performance_starts_with_the_size_of_the_region(
        self,
    ) -> None:
        cloud_simulation = mock.Mock()
        cloud_simulation.take_frame.return_value = create_frame(is_changing=False)
        viewer = create_viewer(cloud_simulation)
        self.assertEqual(list(viewer.describe_performance()), ["simulated air", "cell width", "cells"])
        with mock.patch.object(pygame.display, "set_caption"):
            for _ in range(2):
                viewer.update_scene()
        viewer.picture_times.add_picture(
            num_pixels_x=4,
            num_pixels_z=4,
            start_seconds=0.0,
            stop_seconds=0.2,
        )
        self.assertEqual(viewer.describe_performance()["simulation cost"], "100 ms per frame")

    def test_performance_file_keeps_its_columns(
        self,
    ) -> None:
        cloud_simulation = mock.Mock()
        cloud_simulation.take_frame.side_effect = [
            create_frame(is_changing=False),
            dataclasses.replace(create_frame(is_changing=False), sim_time_s=3.0),
        ]
        viewer = create_viewer(cloud_simulation)
        start_values = viewer.measure_performance()
        self.assertIsNone(start_values["limited_by"])
        with mock.patch.object(pygame.display, "set_caption"):
            for _ in range(2):
                viewer.update_scene()
        viewer.picture_times.add_picture(
            num_pixels_x=4,
            num_pixels_z=4,
            start_seconds=0.0,
            stop_seconds=0.2,
        )
        values = viewer.measure_performance()
        self.assertEqual(list(values), list(start_values))
        self.assertEqual(values["simulation_cost_ms"], 100.0)
        ## two frames right after each other are faster than any target
        self.assertEqual(values["limited_by"], "nothing")

    def test_keys_are_described(
        self,
    ) -> None:
        self.assertEqual(weather_viewer.describe_keys()["2"], "cumulus mediocris")


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
