## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import choose_view
from hlidskjalf.views.choose_view import Views
from huginn import manage_log

## local
from cloud_renderer import (
    cloud_conditions,
    condense_water,
    heat_ground,
    make_landscapes,
    move_air,
    shine_light,
    show_grown_clouds,
)
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.heat_ground import LandHeating
from cloud_renderer.landscape_scene import LandscapeScene
from cloud_renderer.make_landscapes import Landscape

##
## === GLOBAL PARAMS
##

## a picture, a window to move around in, or an animation that goes around the scene once
VIEW: Views = Views.SNAPSHOT
OUTPUT_DIR: Path = Path(__file__).parent
NUM_PASSES: int = 4
CONDITIONS: cloud_conditions.CloudConditions = cloud_conditions.HEAPS
DOMAIN: Domain = Domain(
    extents_m=(9600.0, 6400.0, 12_800.0),
    num_cells=(96, 64, 128),
)
LANDSCAPE: Landscape = Landscape()
## how differently water, plants, rock, and slopes warm the air: 0 is not at all, and 1 is as on a sunny day without wind
GROUND_CONTRAST: float = 0.5
## the ground needs about an hour to make the first clouds
NUM_MINUTES: int = 90
## clouds are rounded off over this distance at the sides of the scene, in m
EDGE_WIDTH_M: float = 600.0
## looking down, only the horizon is behind the clouds, so make it bluer than usual for them to stand out
LIGHTING: Lighting = Lighting(horizon_color=(0.25, 0.45, 0.78))
CAMERA: OrbitCamera = OrbitCamera(
    ## far enough back to see the ice clouds, about 10 km up
    target=(0.0, 0.0, 5100.0),
    distance=29_500.0,
    azimuth=0.42,
    elevation=0.1,
    field_of_view=0.45,
    num_pixels_x=960,
    num_pixels_z=960,
)

##
## === SCENE
##


def make_scene() -> LandscapeScene:
    """Let clouds form by themselves, and put the land below them, which warms the air."""
    atmosphere = cloud_conditions.make_atmosphere(CONDITIONS, domain=DOMAIN)
    state = move_air.advance_until(
        cloud_conditions.start_uneven_air(CONDITIONS, atmosphere=atmosphere),
        atmosphere=atmosphere,
        end_time_s=60.0 * NUM_MINUTES,
        drive=heat_ground.heat_from_land(
            cloud_conditions.make_drive(CONDITIONS, atmosphere=atmosphere),
            land_heating=LandHeating(
                landscape=LANDSCAPE,
                light_direction=LIGHTING.light_direction,
                contrast=GROUND_CONTRAST,
            ),
            domain=DOMAIN,
        ),
    )
    cloud_water_kg_per_kg = condense_water.compute_cloud_water(
        liquid_theta_k=state.liquid_theta_k,
        total_water_kg_per_kg=state.total_water_kg_per_kg,
        atmosphere=atmosphere,
    )
    clouds = show_grown_clouds.make_quick_scene(
        show_grown_clouds.round_off_sides(
            cloud_water_kg_per_kg.astype(numpy.float64),
            domain=DOMAIN,
            edge_width_m=EDGE_WIDTH_M,
        ),
        atmosphere=atmosphere,
        appearance=show_grown_clouds.CloudAppearance(lighting=LIGHTING),
    )
    return LandscapeScene(
        clouds=clouds,
        land=make_landscapes.make_land(LANDSCAPE, box=clouds.cloud.box),
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"growing clouds for {NUM_MINUTES} minutes of their time")
    choose_view.show_scene(
        make_scene(),
        camera=CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="landscape",
        num_passes=NUM_PASSES,
        display_fn=shine_light.convert_to_colors,
    )
    manage_log.log_outcome(
        "finished",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
