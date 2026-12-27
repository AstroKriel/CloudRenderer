## { SCRIPT
"""
Save the same cloud three times: lit by one scattering, by the usual shortcut, and by light that scatters freely.

Run it with `uv run demos/demo_light.py`; the pictures are saved next to it. It takes about a minute. To make the pictures in `gallery/`, set `SAVE_TO_GALLERY` first; that takes a few minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from hlidskjalf import render_pictures
from hlidskjalf.scene_types import OrbitCamera, Scene
from huginn import manage_log

## local
from cloud_renderer import make_noise_clouds, marched_cloud, shine_light, traced_cloud

##
## === GLOBAL PARAMS
##

## larger pictures with less noise, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 480 if SAVE_TO_GALLERY else 320
NUM_PATHS: int = 800 if SAVE_TO_GALLERY else 50

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    cloud = make_noise_clouds.make_cumulus(
        shape=make_noise_clouds.CumulusShape(),
        cell_width=15.0,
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
        ("one_scattering", marched_cloud.MarchedCloudScene(cloud), 4),
        (
            "shortcut",
            marched_cloud.MarchedCloudScene(
                cloud,
                num_octaves=8,
                has_skylight=True,
            ),
            4,
        ),
        ("free_scattering", traced_cloud.TracedCloudScene(cloud), NUM_PATHS),
    ]
    for name, scene, num_passes in renders:
        manage_log.log_task(f"rendering the cloud with {name.replace('_', ' ')}")
        light = render_pictures.render_picture(
            scene,
            camera=camera,
            num_passes=num_passes,
        )
        render_pictures.save_picture(
            shine_light.convert_to_colors(light),
            file_path=OUTPUT_DIR / f"light_{name}.png",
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
