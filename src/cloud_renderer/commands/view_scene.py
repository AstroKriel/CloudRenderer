## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray, OrbitCamera
from hlidskjalf.views import view_scenes
from huginn import manage_log

## local
from cloud_renderer import (
    cloud_conditions,
    shine_light,
    show_grown_clouds,
)
from cloud_renderer.grow_in_background import BackgroundClouds, GrowthPlan
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

PLAN: GrowthPlan = GrowthPlan()
APPEARANCE: CloudAppearance = CloudAppearance()
## clouds are rounded off over this many cells at the sides of the scene
NUM_EDGE_CELLS: int = 6
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False

##
## === COMMAND
##


def make_scene(
    cloud_water: FloatArray,
    *,
    atmosphere: Atmosphere,
) -> MarchedCloudScene:
    return show_grown_clouds.make_quick_scene(
        show_grown_clouds.round_off_sides(
            cloud_water,
            num_edge_cells=NUM_EDGE_CELLS,
        ),
        atmosphere=atmosphere,
        appearance=APPEARANCE,
    )


def view_scene(
    *,
    cloud_type: str,
) -> None:
    """Open a window on clouds that keep forming and vanishing by themselves, and wait until it is closed."""
    manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}; press escape to stop")
    manage_log.log_note("the sky is clear until the first cloud forms, which takes a while")
    conditions = cloud_conditions.CLOUD_TYPES[cloud_type]
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        num_cells_z=PLAN.num_cells_z,
        cell_width=PLAN.cell_width,
    )
    with BackgroundClouds(conditions, plan=PLAN) as clouds:

        def update_scene() -> MarchedCloudScene | None:
            frame = clouds.take_frame()
            if frame is None:
                return None
            return make_scene(frame.cloud_water, atmosphere=atmosphere)

        ## `show_scene` has no way to change the scene while the window is open
        viewer = view_scenes.SceneViewer(
            make_scene(
                numpy.zeros((PLAN.num_cells_x, PLAN.num_cells_x, PLAN.num_cells_z)),
                atmosphere=atmosphere,
            ),
            camera=OrbitCamera(
                target=(0.0, 0.0, 0.4 * PLAN.num_cells_z * PLAN.cell_width),
                distance=1.6 * PLAN.num_cells_x * PLAN.cell_width,
                azimuth=0.3,
                elevation=-0.25,
                field_of_view=0.6,
                num_pixels_x=800,
                num_pixels_z=600,
            ),
            display_fn=shine_light.convert_to_colors,
            update_fn=update_scene,
            show_camera_info=SHOW_CAMERA_INFO,
            title=cloud_type.replace("_", " "),
        )
        viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


## } MODULE
