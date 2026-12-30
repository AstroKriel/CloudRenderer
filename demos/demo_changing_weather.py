## { SCRIPT
"""
Let the weather change from small puffs to towers and back while the clouds keep growing, and save an animation.

Run it with `uv run demos/demo_changing_weather.py`; the animation is saved next to it. It takes a few minutes. The same happens live with `uv run cloud_renderer view-scene --changing-weather`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray, OrbitCamera
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from cloud_renderer import (
    cloud_conditions,
    condense_water,
    move_air,
    shine_light,
    show_grown_clouds,
)
from cloud_renderer.change_weather import ChangingWeather, WeatherChanges
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

OUTPUT_DIR: Path = Path(__file__).parent
DOMAIN: Domain = Domain(
    extents_m=(6400.0, 6400.0, 12_800.0),
    num_cells=(64, 64, 128),
)
## the type to start with, and the minutes at which to ask for another one
START_TYPE: str = "small_puffs"
REQUESTS: dict[int, str] = {
    70: "towers",
    220: "small_puffs",
}
CHANGES: WeatherChanges = WeatherChanges(change_time_s=3600.0)
## the animation shows this stretch of time
START_MINUTE: int = 50
END_MINUTE: int = 350
FRAME_MINUTES: int = 3
PLAYBACK_FRAME_TIME_S: float = 0.12  # in the saved animation
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 5400.0),
    distance=24_000.0,
    azimuth=0.3,
    elevation=-0.25,
    field_of_view=0.6,
    num_pixels_x=320,
    num_pixels_z=240,
)
## clouds are rounded off over this distance at the sides of the scene, in m
EDGE_WIDTH_M: float = 600.0

##
## === ANIMATION
##


def render_pictures_over_time() -> list[FloatArray]:
    conditions = cloud_conditions.CLOUD_TYPES[START_TYPE]
    changing_weather = ChangingWeather(
        conditions,
        domain=DOMAIN,
        changes=CHANGES,
    )
    state = cloud_conditions.start_uneven_air(
        conditions,
        atmosphere=changing_weather.weather.atmosphere,
    )
    pictures: list[FloatArray] = []
    for minute in range(END_MINUTE):
        if minute in REQUESTS:
            changing_weather.request_conditions(
                cloud_conditions.CLOUD_TYPES[REQUESTS[minute]],
                time_s=state.time_s,
            )
            manage_log.log_note(f"minute {minute}: changing to {REQUESTS[minute].replace('_', ' ')}")
        state = changing_weather.advance(state)
        atmosphere = changing_weather.weather.atmosphere
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time_s=60.0 * (minute + 1),
            drive=changing_weather.weather.drive,
        )
        if minute < START_MINUTE or minute % FRAME_MINUTES != 0:
            continue
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_theta_k=state.liquid_theta_k,
            total_water_kg_per_kg=state.total_water_kg_per_kg,
            atmosphere=atmosphere,
        )
        light = render_pictures.render_picture(
            show_grown_clouds.make_quick_scene(
                show_grown_clouds.round_off_sides(
                    cloud_water_kg_per_kg.astype(numpy.float64),
                    domain=DOMAIN,
                    edge_width_m=EDGE_WIDTH_M,
                ),
                atmosphere=atmosphere,
                appearance=show_grown_clouds.CloudAppearance(),
            ),
            camera=CAMERA,
        )
        pictures.append(shine_light.convert_to_colors(light))
    return pictures


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"growing clouds for {END_MINUTE} minutes of their time")
    pictures = render_pictures_over_time()
    render_pictures.save_animation(
        pictures,
        file_path=OUTPUT_DIR / "changing_weather.gif",
        num_seconds=PLAYBACK_FRAME_TIME_S * len(pictures),
    )
    manage_log.log_outcome(
        f"saved the animation in {OUTPUT_DIR}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
