## { SCRIPT
"""
Open a window on a cumulus made from noise; drag to rotate it, scroll to zoom, and press escape to stop.

Run it with `uv run demos/demo_noise_cloud.py`. It starts noisy, and clears up while the mouse rests.
"""

##
## === DEPENDENCIES
##

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import view_scenes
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

NUM_PASSES: int = 400

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("opening a cumulus made from noise; press escape to stop")
    cloud = make_noise_clouds.make_cumulus(
        shape=make_noise_clouds.CumulusShape(),
        cell_width=15.0,
        seed=3,
    )
    viewer = view_scenes.SceneViewer(
        traced_cloud.TracedCloudScene(cloud),
        camera=OrbitCamera(
            target=(0.0, 0.0, 1150.0),
            distance=4200.0,
            azimuth=0.3,
            elevation=-0.25,
            field_of_view=0.6,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        num_passes=NUM_PASSES,
        display_fn=shine_light.convert_to_colors,
        title="cumulus",
    )
    viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
