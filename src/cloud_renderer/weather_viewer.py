## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import time

from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

## third-party
import pygame

## personal
from hlidskjalf.scene_types import OrbitalCamera, Scene
from hlidskjalf.views import view_scenes
from hlidskjalf.views.draw_text_boxes import DEFAULT_TEXT_BOX_STYLE, TextBoxStyle
from hlidskjalf.views.place_window import DEFAULT_WINDOW_PLACEMENT, WindowPlacement
from hlidskjalf.views.save_performance import PerformanceValue

## local
from cloud_renderer import (
    condition_types,
    measure_cloud_frames,
    shine_light,
)
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.measure_cloud_frames import CloudFrameTimes
from cloud_renderer.simulate_clouds import (
    CloudFrame,
    CloudSimulation,
    SimulationSettings,
)

##
## === TYPE ALIASES
##

CreateSceneFn: TypeAlias = Callable[[CloudFrame], Scene]

##
## === GLOBAL PARAMS
##

RANDOM_KEY: int = pygame.K_0
## the first type of cloud has key 1; there are no more than nine such keys
CONDITIONS_BY_KEY: dict[int, CloudConditions] = dict(
    zip(range(pygame.K_1, pygame.K_9 + 1), condition_types.CLOUD_TYPES.values(), strict=False),
)

##
## === WINDOW TITLE
##


def describe_keys() -> dict[str, str]:
    """Say which weather each key asks for, by key."""
    weather_by_key = {
        str(_key_index): _cloud_type.replace("_", " ")
        for _key_index, _cloud_type in zip(range(1, 10), condition_types.CLOUD_TYPES, strict=False)
    }
    return {**weather_by_key, "0": "random cloud types"}


def describe_weather(
    cloud_frame: CloudFrame,
) -> str:
    """Name the type of cloud that the weather makes, or is on its way to."""
    weather_name = "clouds of your own"
    for cloud_type, cloud_conditions in condition_types.CLOUD_TYPES.items():
        if cloud_conditions == cloud_frame.cloud_conditions:
            weather_name = cloud_type.replace("_", " ")
    if cloud_frame.is_changing:
        return f"changing to {weather_name}"
    else:
        return weather_name


##
## === VIEWER
##


class WeatherViewer(view_scenes.SceneViewer):
    """
    A window on a simulation that keeps going, where the number keys ask for other weather; the title says which weather it is.

    `create_scene_fn` turns each frame of the clouds into what is drawn. `simulation_settings` are the ones that the clouds are simulated with, which the performance compares their speed with.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        cloud_simulation: CloudSimulation,
        simulation_settings: SimulationSettings,
        create_scene_fn: CreateSceneFn,
        orbital_camera: OrbitalCamera,
        title: str,
        show_camera_info: bool = False,
        show_performance: bool = False,
        performance_file_path: Path | None = None,
        text_box_style: TextBoxStyle = DEFAULT_TEXT_BOX_STYLE,
        window_placement: WindowPlacement = DEFAULT_WINDOW_PLACEMENT,
    ) -> None:
        super().__init__(
            scene,
            orbital_camera=orbital_camera,
            display_fn=shine_light.convert_to_colors,
            latest_scene_fn=self._take_scene,
            show_camera_info=show_camera_info,
            show_performance=show_performance,
            performance_file_path=performance_file_path,
            text_box_style=text_box_style,
            window_placement=window_placement,
            title=title,
        )
        self._cloud_simulation: CloudSimulation = cloud_simulation
        self._create_scene_fn: CreateSceneFn = create_scene_fn
        self._cloud_frame_times: CloudFrameTimes = CloudFrameTimes(simulation_settings)

    def _take_scene(
        self,
    ) -> Scene | None:
        cloud_frame = self._cloud_simulation.take_frame()
        if cloud_frame is None:
            return None
        self._cloud_frame_times.add_frame(cloud_frame, arrival_s=time.perf_counter())
        title = describe_weather(cloud_frame)
        if title != self.title:
            self.title: str = title
            pygame.display.set_caption(title)
        return self._create_scene_fn(cloud_frame)

    def describe_performance(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
    ) -> dict[str, str]:
        """Write the size of the region, then how quickly its clouds are drawn and simulated."""
        return {
            **measure_cloud_frames.describe_size(self._cloud_frame_times.simulation_settings),
            **super().describe_performance(),
            **self._cloud_frame_times.describe(drawing_time_s=self.picture_times.drawing_seconds),
        }

    def measure_performance(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
    ) -> dict[str, PerformanceValue]:
        """Give what `describe_performance` writes as numbers, for the performance file."""
        return {
            **measure_cloud_frames.measure_size(self._cloud_frame_times.simulation_settings),
            **super().measure_performance(),
            **self._cloud_frame_times.measure(drawing_time_s=self.picture_times.drawing_seconds),
        }

    def handle_event(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
        event: pygame.event.Event,
    ) -> None:
        if event.type == pygame.KEYDOWN and event.key == RANDOM_KEY:
            self._cloud_simulation.request_random_weather()
        elif event.type == pygame.KEYDOWN and event.key in CONDITIONS_BY_KEY:
            self._cloud_simulation.request_conditions(CONDITIONS_BY_KEY[event.key])
        else:
            super().handle_event(event)


## } MODULE
