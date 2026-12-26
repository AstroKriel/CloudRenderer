## { SCRIPT
"""
Open a window on clouds that keep forming and vanishing by themselves, for as long as it stays open.

Run it with `uv run scripts/view_live_clouds.py`. Drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop. To change the weather, edit `CONDITIONS` below. The sky is clear at first, until the first cloud forms.
"""

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from hlidskjalf import view_scenes
from hlidskjalf.scene_types import FloatArray, OrbitCamera
from huginn import manage_log

## local
from cloud_renderer import cloud_conditions, shine_daylight, show_grown_clouds
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.grow_in_background import BackgroundClouds, GrowthPlan
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

## to change one condition, use for example `dataclasses.replace(cloud_conditions.TOWERS, wind_shear=0.002)`
CONDITIONS: CloudConditions = cloud_conditions.TOWERS
PLAN: GrowthPlan = GrowthPlan()
APPEARANCE: CloudAppearance = CloudAppearance()
NUM_EDGE_CELLS: int = 6

##
## === PROGRAM MAIN
##


def make_scene(
    cloud_water: FloatArray,
) -> MarchedCloudScene:
    return show_grown_clouds.make_quick_scene(
        show_grown_clouds.round_off_sides(
            cloud_water,
            num_edge_cells=NUM_EDGE_CELLS,
        ),
        atmosphere=cloud_conditions.make_atmosphere(
            CONDITIONS,
            num_cells_z=PLAN.num_cells_z,
            cell_width=PLAN.cell_width,
        ),
        appearance=APPEARANCE,
    )


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("growing clouds; press escape to stop")
    with BackgroundClouds(CONDITIONS, plan=PLAN) as clouds:

        def update_scene() -> MarchedCloudScene | None:
            frame = clouds.take_frame()
            if frame is None:
                return None
            return make_scene(frame.cloud_water)

        viewer = view_scenes.SceneViewer(
            make_scene(numpy.zeros((PLAN.num_cells_x, PLAN.num_cells_x, PLAN.num_cells_z))),
            camera=OrbitCamera(
                target=(0.0, 0.0, 0.4 * PLAN.num_cells_z * PLAN.cell_width),
                distance=1.6 * PLAN.num_cells_x * PLAN.cell_width,
                azimuth=0.3,
                elevation=-0.1,
                field_of_view=0.6,
                num_pixels_x=800,
                num_pixels_z=600,
            ),
            display_fn=shine_daylight.convert_to_colors,
            update_fn=update_scene,
            title="clouds",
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
