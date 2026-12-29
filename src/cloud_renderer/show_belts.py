## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer import make_landscapes, show_grown_clouds
from cloud_renderer.belt_types import Belt
from cloud_renderer.landscape_scene import LandscapeScene
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.make_landscapes import Landscape
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

## more than a cloud holds, in kg per kg of air: lifting air from the ground up to a lid at 3 km condenses 4.6e-3.
## the most in the clouds of the moment would do too, but it jumps, and then the ends of the belt flicker
MAX_CLOUD_WATER_KG_PER_KG: float = 5e-3

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BeltView:
    """
    What is in view at one time.

    Fields
    ---
    - `cloud_water_kg_per_kg`:
        One cell longer along x than the view, because the view rarely starts right between two cells.

    - `box`:
        The outer edges of those cells, around a view that is centred on x = y = 0.
    """

    cloud_water_kg_per_kg: FloatArray
    box: Box


##
## === RING TO VIEW
##


def take_view(
    cloud_water_kg_per_kg: FloatArray,
    *,
    belt: Belt,
    time_seconds: float,
) -> BeltView:
    """Cut out the part of the ring that is in view at `time_seconds`."""
    if cloud_water_kg_per_kg.shape != belt.air_domain.num_cells:
        raise ValueError(
            f"`cloud_water_kg_per_kg` must cover the whole ring, with shape {belt.air_domain.num_cells}; got"
            f" {cloud_water_kg_per_kg.shape}.",
        )
    extent_x_m, extent_y_m, extent_z_m = belt.view_domain.extents_m
    cell_width_m = belt.view_domain.cell_widths_m[0]
    num_view_cells = belt.view_domain.num_cells[0] + 1
    num_passed_cells, cell_fraction = divmod(belt.speed_m_per_s * time_seconds / cell_width_m, 1.0)
    cell_indices = (int(num_passed_cells) + numpy.arange(num_view_cells)) % cloud_water_kg_per_kg.shape[0]
    lower_x_m = -0.5 * extent_x_m - cell_fraction * cell_width_m
    return BeltView(
        cloud_water_kg_per_kg=cloud_water_kg_per_kg[cell_indices],
        box=Box(
            lower_corner=(lower_x_m, -0.5 * extent_y_m, 0.0),
            upper_corner=(lower_x_m + num_view_cells * cell_width_m, 0.5 * extent_y_m, extent_z_m),
        ),
    )


def fade_view(
    view: BeltView,
    *,
    belt: Belt,
    end_width_m: float,
    edge_width_m: float,
) -> BeltView:
    """
    Take water away near the outside of the view, so that clouds grow in at one end of the belt and shrink at the other.

    This happens within `end_width_m` of the two ends, and within `edge_width_m` of the two long sides, both in m.
    """
    side_weights: list[FloatArray] = []
    for axis_index, (param_name, fade_width_m) in enumerate(
        (("end_width_m", end_width_m), ("edge_width_m", edge_width_m))):
        extent = belt.view_domain.extents_m[axis_index]
        cell_width_m = belt.view_domain.cell_widths_m[axis_index]
        if not 0.0 < fade_width_m <= 0.5 * extent:
            raise ValueError(
                f"`{param_name}` must be above 0 and at most half of the view, {0.5 * extent} m; got {fade_width_m}.",
            )
        cell_indices = numpy.arange(view.cloud_water_kg_per_kg.shape[axis_index], dtype=numpy.float64)
        cell_centers_m: FloatArray = numpy.asarray(
            view.box.lower_corner[axis_index] + cell_width_m * (cell_indices + 0.5),
            dtype=numpy.float64,
        )
        side_weights.append(
            show_grown_clouds.compute_side_weights(
                0.5 * (extent - cell_width_m) - numpy.abs(cell_centers_m),
                edge_width_m=fade_width_m,
            ),
        )
    return BeltView(
        cloud_water_kg_per_kg=show_grown_clouds.wear_down_sides(
            view.cloud_water_kg_per_kg,
            side_weights_x=side_weights[0],
            side_weights_y=side_weights[1],
            removed_water_kg_per_kg=MAX_CLOUD_WATER_KG_PER_KG,
        ),
        box=view.box,
    )


##
## === VIEW TO SCENE
##


@dataclass(frozen=True)
class BeltAppearance:
    """
    What changes the picture of a belt but not the air, so that trying other values needs no new simulation.

    Fields
    ---
    - `end_width_m`, `edge_width_m`:
        In m; see `fade_view`. The ends are wider, because clouds move through them.
    """

    clouds: CloudAppearance = CloudAppearance()
    landscape: Landscape = Landscape()
    end_width_m: float = 1800.0
    edge_width_m: float = 600.0


def make_belt_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    belt: Belt,
    time_seconds: float,
    atmosphere: Atmosphere,
    appearance: BeltAppearance,
) -> LandscapeScene:
    """Show the part of the ring that is in view at `time_seconds`, above the land that has come into view by then."""
    view = fade_view(
        take_view(
            cloud_water_kg_per_kg,
            belt=belt,
            time_seconds=time_seconds,
        ),
        belt=belt,
        end_width_m=appearance.end_width_m,
        edge_width_m=appearance.edge_width_m,
    )
    extent_x_m, extent_y_m, extent_z_m = belt.view_domain.extents_m
    return LandscapeScene(
        clouds=show_grown_clouds.make_quick_scene(
            view.cloud_water_kg_per_kg,
            atmosphere=atmosphere,
            appearance=appearance.clouds,
            box=view.box,
        ),
        land=make_landscapes.make_land(
            appearance.landscape,
            box=Box(
                lower_corner=(-0.5 * extent_x_m, -0.5 * extent_y_m, 0.0),
                upper_corner=(0.5 * extent_x_m, 0.5 * extent_y_m, extent_z_m),
            ),
            passed_distance_m=belt.speed_m_per_s * time_seconds,
        ),
    )


## } MODULE
