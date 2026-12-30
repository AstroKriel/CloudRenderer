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
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.grow_in_background import BackgroundClouds, GrowthPlan
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

PLAN: GrowthPlan = GrowthPlan(
    ## raise this to fast forward
    playback_multiple=1.0,
)
APPEARANCE: CloudAppearance = CloudAppearance()
## clouds are rounded off over this distance at the sides of the scene, in m
EDGE_WIDTH_M: float = 600.0
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False

##
## === COMMAND
##


def make_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
) -> MarchedCloudScene:
    return show_grown_clouds.make_quick_scene(
        show_grown_clouds.round_off_sides(
            cloud_water_kg_per_kg,
            domain=atmosphere.domain,
            edge_width_m=EDGE_WIDTH_M,
        ),
        atmosphere=atmosphere,
        appearance=APPEARANCE,
    )


def make_camera(
    conditions: CloudConditions,
) -> OrbitCamera:
    """Place the camera that the window opens with, further back for clouds that can grow tall."""
    view_height_m = max(4800.0, 0.8 * cloud_conditions.estimate_cloud_top(conditions))
    return OrbitCamera(
        target=(0.0, 0.0, 0.4 * view_height_m),
        distance=2.1 * view_height_m,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.6,
        num_pixels_x=800,
        num_pixels_z=600,
    )


def view_scene(
    *,
    cloud_type: str,
) -> None:
    """Open a window on clouds that keep forming and vanishing by themselves, and wait until it is closed."""
    manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}; press escape to stop")
    manage_log.log_note("the sky is clear until the first cloud forms, which takes a while")
    conditions = cloud_conditions.CLOUD_TYPES[cloud_type]
    for distortion in cloud_conditions.describe_distortions(conditions, domain=PLAN.domain):
        manage_log.log_outcome(
            distortion,
            status=manage_log.OutcomeStatus.WARNING,
        )
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        domain=PLAN.domain,
    )
    with BackgroundClouds(conditions, plan=PLAN) as clouds:

        def update_scene() -> MarchedCloudScene | None:
            frame = clouds.take_frame()
            if frame is None:
                return None
            return make_scene(frame.cloud_water_kg_per_kg, atmosphere=atmosphere)

        ## `show_scene` has no way to change the scene while the window is open
        viewer = view_scenes.SceneViewer(
            make_scene(
                numpy.zeros(PLAN.domain.num_cells),
                atmosphere=atmosphere,
            ),
            camera=make_camera(conditions),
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
