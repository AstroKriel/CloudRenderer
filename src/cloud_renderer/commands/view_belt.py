## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import view_scenes
from huginn import manage_log

## local
from cloud_renderer import (
    belt_types,
    cloud_conditions,
    shine_light,
    show_belts,
)
from cloud_renderer.belt_types import Belt
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.grow_in_background import BackgroundClouds, GrowthPlan
from cloud_renderer.heat_ground import LandHeating
from cloud_renderer.landscape_scene import LandscapeScene
from cloud_renderer.show_belts import BeltAppearance
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

BELT: Belt = Belt(
    view_domain=Domain(
        extents_m=(9600.0, 4800.0, 12_800.0),
        num_cells=(96, 48, 128),
    ),
)
APPEARANCE: BeltAppearance = BeltAppearance(
    ## looking down, only the horizon is behind the clouds, so make it bluer than usual for them to stand out
    clouds=CloudAppearance(lighting=Lighting(horizon_color=(0.25, 0.45, 0.78))),
)
PLAN: GrowthPlan = GrowthPlan(
    domain=BELT.air_domain,
    speed_up=30.0,
    ## raise this to fast forward
    playback_multiple=1.0,
    ## the land that is drawn, in the light that it is drawn in
    land_heating=LandHeating(
        landscape=APPEARANCE.landscape,
        light_direction=APPEARANCE.clouds.lighting.light_direction,
        belt=BELT,
    ),
)
## land takes longer to draw than clouds, so the window is smaller than that of `view-scene`
NUM_PIXELS_X: int = 560
NUM_PIXELS_Z: int = 480
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False

##
## === COMMAND
##


def view_belt(
    *,
    cloud_type: str,
) -> None:
    """Open a window on clouds that pass by above a landscape without end, and wait until it is closed."""
    manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}; press escape to stop")
    manage_log.log_note("the sky is clear until the first cloud forms, which takes a while")
    conditions = cloud_conditions.CLOUD_TYPES[cloud_type]
    ## the part in view may be narrower than the ring, but the air only feels the ring
    distortions = [
        *cloud_conditions.describe_distortions(conditions, domain=PLAN.domain),
        *belt_types.describe_repetition(BELT),
    ]
    for distortion in distortions:
        manage_log.log_outcome(
            distortion,
            status=manage_log.OutcomeStatus.WARNING,
        )
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        domain=PLAN.domain,
    )
    with BackgroundClouds(conditions, plan=PLAN) as clouds:

        def update_scene() -> LandscapeScene | None:
            frame = clouds.take_frame()
            if frame is None:
                return None
            return show_belts.make_belt_scene(
                frame.cloud_water_kg_per_kg,
                belt=BELT,
                time_s=frame.time_s,
                atmosphere=atmosphere,
                appearance=APPEARANCE,
            )

        ## `show_scene` has no way to change the scene while the window is open
        viewer = view_scenes.SceneViewer(
            show_belts.make_belt_scene(
                numpy.zeros(PLAN.domain.num_cells),
                belt=BELT,
                time_s=0.0,
                atmosphere=atmosphere,
                appearance=APPEARANCE,
            ),
            camera=OrbitCamera(
                ## far enough back to see the ice clouds, about 10 km up
                target=(0.0, 0.0, 5100.0),
                distance=3.2 * BELT.view_domain.extents_m[0],
                azimuth=0.42,
                elevation=0.12,
                field_of_view=0.45,
                num_pixels_x=NUM_PIXELS_X,
                num_pixels_z=NUM_PIXELS_Z,
            ),
            display_fn=shine_light.convert_to_colors,
            update_fn=update_scene,
            show_camera_info=SHOW_CAMERA_INFO,
            title=f"{cloud_type.replace('_', ' ')} on a belt",
        )
        viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


## } MODULE
