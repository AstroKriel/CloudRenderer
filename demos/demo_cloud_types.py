## { SCRIPT
"""
Let the ground warm the air until clouds form by themselves, and save an animation for each type of cloud.

Run it with `uv run demos/demo_cloud_types.py`; the animations are saved next to it. It takes a few minutes. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes a few minutes too.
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
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

## finer cells and larger pictures, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
DOMAIN: Domain = Domain(
    extents_m=(6400.0, 6400.0, 12_800.0),
    num_cells=(100, 100, 200) if SAVE_TO_GALLERY else (64, 64, 128),
)
## the type that README.md shows
GALLERY_TYPE: str = "small_puffs"
NUM_PIXELS_X: int = 480 if SAVE_TO_GALLERY else 320
NUM_PASSES: int = 4 if SAVE_TO_GALLERY else 1
## clouds are rounded off over this distance at the sides of the scene, in m
EDGE_WIDTH_M: float = 600.0
## the animation shows this stretch of time, with one frame a minute
START_MINUTE: int = 60
END_MINUTE: int = 110
PLAYBACK_FRAME_TIME_S: float = 0.1  # in the saved animation

##
## === ANIMATION
##


def render_pictures_over_time(
    conditions: CloudConditions,
) -> list[FloatArray]:
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        domain=DOMAIN,
    )
    drive = cloud_conditions.make_drive(conditions, atmosphere=atmosphere)
    state = cloud_conditions.start_uneven_air(
        conditions,
        atmosphere=atmosphere,
    )
    ## step back for clouds that can grow tall
    view_height_m = max(4800.0, 0.8 * cloud_conditions.estimate_cloud_top(conditions))
    camera = OrbitCamera(
        target=(0.0, 0.0, 0.4 * view_height_m),
        distance=2.1 * view_height_m,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.6,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=3 * NUM_PIXELS_X // 4,
    )
    pictures: list[FloatArray] = []
    for minute in range(START_MINUTE, END_MINUTE):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time_s=60.0 * minute,
            drive=drive,
        )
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
            camera=camera,
            num_passes=NUM_PASSES,
        )
        pictures.append(shine_light.convert_to_colors(light))
    return pictures


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    cloud_types = (GALLERY_TYPE, ) if SAVE_TO_GALLERY else tuple(cloud_conditions.CLOUD_TYPES)
    for cloud_type in cloud_types:
        manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}")
        pictures = render_pictures_over_time(cloud_conditions.CLOUD_TYPES[cloud_type])
        render_pictures.save_animation(
            pictures,
            file_path=OUTPUT_DIR / f"type_{cloud_type}.gif",
            num_seconds=PLAYBACK_FRAME_TIME_S * len(pictures),
        )
    manage_log.log_outcome(
        f"saved the animations in {OUTPUT_DIR}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
