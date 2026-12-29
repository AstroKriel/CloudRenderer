## { SCRIPT
"""
Look at a cumulus made from noise: explore it in a window, save a picture of it, or save an animation that goes around it.

Run it with `uv run demos/demo_noise_cloud.py`; `VIEW` chooses what it does. The window starts noisy, and clears up while the mouse rests. When it closes, the script prints the view it was left at. Paste that into `CAMERA` to save it as a snapshot or an orbit, next to this script; an orbit takes many minutes, unless `NUM_PASSES` is lower.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import camera_info, choose_view
from hlidskjalf.views.choose_view import Views
from huginn import manage_log

## local
from cloud_renderer import (
    make_noise_clouds,
    shine_light,
    traced_cloud,
)

##
## === GLOBAL PARAMS
##

## a window to explore, one picture, or an animation; see `Views`
VIEW: Views = Views.INTERACTIVE
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False
OUTPUT_DIR: Path = Path(__file__).parent
NUM_PASSES: int = 400
CAMERA: OrbitCamera = OrbitCamera(
    target=(0.0, 0.0, 1150.0),
    distance=4200.0,
    azimuth=0.3,
    elevation=-0.25,
    field_of_view=0.6,
    num_pixels_x=800,
    num_pixels_z=600,
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"showing a cumulus made from noise; view: {VIEW.value}")
    cloud = make_noise_clouds.make_cumulus(
        shape=make_noise_clouds.CumulusShape(),
        cell_width_m=15.0,
        seed=3,
    )
    last_camera = choose_view.show_scene(
        traced_cloud.TracedCloudScene(cloud),
        camera=CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="cumulus",
        num_passes=NUM_PASSES,
        display_fn=shine_light.convert_to_colors,
        show_camera_info=SHOW_CAMERA_INFO,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_note("to save this view, paste these lines into `CAMERA`, and change `VIEW`:")
        manage_log.log_return(camera_info.format_camera_lines(last_camera))
    else:
        manage_log.log_outcome(
            f"saved the {VIEW.value} in {OUTPUT_DIR}",
            status=manage_log.OutcomeStatus.SUCCESS,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
