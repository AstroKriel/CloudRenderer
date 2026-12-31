## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import time
from collections.abc import Callable
from typing import TypeAlias

## third-party
import pygame

## personal
from hlidskjalf.scene_types import OrbitalCamera, Scene
from hlidskjalf.views import view_scenes

## local
from cloud_renderer import condition_types, measure_growth, shine_light
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.grow_in_background import (
    BackgroundSimulation,
    CloudFrame,
    SimulationSettings,
)
from cloud_renderer.measure_growth import GrowthTimes

##
## === TYPE ALIASES
##

MakeSceneFn: TypeAlias = Callable[[CloudFrame], Scene]

##
## === GLOBAL PARAMS
##

RANDOM_KEY: int = pygame.K_0
## the first type of cloud has key 1; there are no more than nine such keys
CONDITIONS_BY_KEY: dict[int, CloudConditions] = dict(
    zip(
        range(pygame.K_1, pygame.K_9 + 1),
        condition_types.CLOUD_TYPES.values(),
        strict=False,
    ),
)

##
## === WINDOW TITLE
##


def describe_keys() -> str:
    """Say which key asks for which weather."""
    key_texts = [
        f"{_key_index} for {_cloud_type.replace('_', ' ')}"
        for _key_index, _cloud_type in zip(range(1, 10), condition_types.CLOUD_TYPES, strict=False)
    ]
    return f"press {', '.join(key_texts)}, or 0 for weather that keeps changing at random"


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
    A window on clouds that keep growing, where the number keys ask for other weather; the title says which weather it is.

    `make_scene_fn` turns each frame of the clouds into what is drawn. `simulation_settings` are the ones that the clouds grow by, which `show_performance` compares their speed with.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        background_simulation: BackgroundSimulation,
        simulation_settings: SimulationSettings,
        make_scene_fn: MakeSceneFn,
        orbital_camera: OrbitalCamera,
        title: str,
        show_camera_info: bool = False,
        show_performance: bool = False,
    ) -> None:
        super().__init__(
            scene,
            orbital_camera=orbital_camera,
            display_fn=shine_light.convert_to_colors,
            latest_scene_fn=self._take_scene,
            show_camera_info=show_camera_info,
            show_performance=show_performance,
            title=title,
        )
        self._background_simulation: BackgroundSimulation = background_simulation
        self._make_scene_fn: MakeSceneFn = make_scene_fn
        self._growth_times: GrowthTimes = GrowthTimes(simulation_settings)

    def _take_scene(
        self,
    ) -> Scene | None:
        cloud_frame = self._background_simulation.take_frame()
        if cloud_frame is None:
            return None
        self._growth_times.add_frame(cloud_frame, arrival_s=time.perf_counter())
        title = describe_weather(cloud_frame)
        if title != self.title:
            self.title: str = title
            pygame.display.set_caption(title)
        return self._make_scene_fn(cloud_frame)

    def describe_performance(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
    ) -> dict[str, str]:
        """Write the size of the region, then how quickly its clouds are drawn and grow."""
        return {
            **measure_growth.describe_size(self._growth_times.simulation_settings),
            **super().describe_performance(),
            **self._growth_times.describe(drawing_time_s=self.picture_times.drawing_seconds),
        }

    def handle_event(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
        event: pygame.event.Event,
    ) -> None:
        if event.type == pygame.KEYDOWN and event.key == RANDOM_KEY:
            self._background_simulation.request_random_weather()
        elif event.type == pygame.KEYDOWN and event.key in CONDITIONS_BY_KEY:
            self._background_simulation.request_conditions(CONDITIONS_BY_KEY[event.key])
        else:
            super().handle_event(event)


## } MODULE
