## { SCRIPT
"""
Shape a cloud from random noise, and render it three times: with light that scatters once, with the usual shortcut, and with light that scatters freely.

Nothing is simulated here. Light that scatters once leaves the cloud almost black, so its white comes from light that scatters many times. Run it with `uv run demos/demo_rendered_noise.py`; the pictures are saved next to it. It takes about a minute. To make the ones in `gallery/`, set `SAVE_TO_GALLERY` first; that takes several minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from hlidskjalf.scene_types import OrbitCamera, Scene
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from cloud_renderer import (
    make_noise_clouds,
    marched_cloud,
    shine_light,
    traced_cloud,
)

##
## === GLOBAL PARAMS
##

## larger pictures with less grain, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 640 if SAVE_TO_GALLERY else 480
## each path of light is random, so the grain falls as one over the square root of this
NUM_PATHS: int = 400 if SAVE_TO_GALLERY else 100

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    cloud = make_noise_clouds.make_cumulus(
        shape=make_noise_clouds.CumulusShape(),
        cell_width_m=15.0,
        seed=3,
    )
    camera = OrbitCamera(
        target=(0.0, 0.0, 1150.0),
        distance=4200.0,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.45,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=3 * NUM_PIXELS_X // 4,
    )
    renders: list[tuple[str, Scene, int]] = [
        ("once", marched_cloud.MarchedCloudScene(cloud), 4),
        (
            "shortcut",
            marched_cloud.MarchedCloudScene(
                cloud,
                num_octaves=8,
                has_skylight=True,
            ),
            4,
        ),
        ("freely", traced_cloud.TracedCloudScene(cloud), NUM_PATHS),
    ]
    for name, scene, num_passes in renders:
        manage_log.log_task(f"rendering the cloud; scattering: {name}")
        light = render_pictures.render_picture(
            scene,
            camera=camera,
            num_passes=num_passes,
        )
        render_pictures.save_picture(
            shine_light.convert_to_colors(light),
            file_path=OUTPUT_DIR / f"rendered_noise-scattering={name}.png",
        )
    manage_log.log_outcome(
        f"saved the pictures in {OUTPUT_DIR}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
