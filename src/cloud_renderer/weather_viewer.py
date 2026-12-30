## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from typing import TypeAlias

## third-party
import pygame

## personal
from hlidskjalf.scene_types import OrbitCamera, Scene
from hlidskjalf.views import view_scenes

## local
from cloud_renderer import cloud_conditions, shine_light
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.grow_in_background import BackgroundClouds, CloudFrame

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
        cloud_conditions.CLOUD_TYPES.values(),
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
        for _key_index, _cloud_type in zip(range(1, 10), cloud_conditions.CLOUD_TYPES, strict=False)
    ]
    return f"press {', '.join(key_texts)}, or 0 for weather that keeps changing at random"


def describe_weather(
    frame: CloudFrame,
) -> str:
    """Name the type of cloud that the weather makes, or is on its way to."""
    weather_name = "clouds of your own"
    for cloud_type, conditions in cloud_conditions.CLOUD_TYPES.items():
        if conditions == frame.conditions:
            weather_name = cloud_type.replace("_", " ")
    if frame.is_changing:
        return f"changing to {weather_name}"
    else:
        return weather_name


##
## === VIEWER
##


class WeatherViewer(view_scenes.SceneViewer):
    """
    A window on clouds that keep growing, where the number keys ask for other weather; the title says which weather it is.

    `make_scene_fn` turns each frame of the clouds into what is drawn.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        clouds: BackgroundClouds,
        make_scene_fn: MakeSceneFn,
        camera: OrbitCamera,
        title: str,
        show_camera_info: bool = False,
    ) -> None:
        super().__init__(
            scene,
            camera=camera,
            display_fn=shine_light.convert_to_colors,
            update_fn=self._take_scene,
            show_camera_info=show_camera_info,
            title=title,
        )
        self._clouds: BackgroundClouds = clouds
        self._make_scene_fn: MakeSceneFn = make_scene_fn

    def _take_scene(
        self,
    ) -> Scene | None:
        frame = self._clouds.take_frame()
        if frame is None:
            return None
        title = describe_weather(frame)
        if title != self.title:
            self.title: str = title
            pygame.display.set_caption(title)
        return self._make_scene_fn(frame)

    def handle_event(  # pyright: ignore[reportImplicitOverride]  # `typing.override` needs Python 3.12
        self,
        event: pygame.event.Event,
    ) -> None:
        if event.type == pygame.KEYDOWN and event.key == RANDOM_KEY:
            self._clouds.request_random()
        elif event.type == pygame.KEYDOWN and event.key in CONDITIONS_BY_KEY:
            self._clouds.request_conditions(CONDITIONS_BY_KEY[event.key])
        else:
            super().handle_event(event)


## } MODULE
