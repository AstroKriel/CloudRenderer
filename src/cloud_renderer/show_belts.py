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
MAX_CLOUD_WATER: float = 5e-3

##
## === DATA TYPES
##


@dataclass(frozen=True)
class BeltView:
    """
    What is in view at one time.

    Fields
    ---
    - `cloud_water`:
        One cell longer along x than the view, because the view rarely starts right between two cells.

    - `box`:
        The outer edges of those cells, around a view that is centred on x = y = 0.
    """

    cloud_water: FloatArray
    box: Box


##
## === RING TO VIEW
##


def take_view(
    cloud_water: FloatArray,
    *,
    belt: Belt,
    time: float,
) -> BeltView:
    """Cut out the part of the ring that is in view at `time`, in s."""
    if cloud_water.shape != belt.air_domain.num_cells:
        raise ValueError(
            f"`cloud_water` must cover the whole ring, with shape {belt.air_domain.num_cells}; got"
            f" {cloud_water.shape}.",
        )
    extent_x, extent_y, extent_z = belt.view_domain.extents
    cell_width = belt.view_domain.cell_widths[0]
    num_view_cells = belt.view_domain.num_cells[0] + 1
    num_passed_cells, cell_fraction = divmod(belt.speed * time / cell_width, 1.0)
    cell_indices = (int(num_passed_cells) + numpy.arange(num_view_cells)) % cloud_water.shape[0]
    lower_x = -0.5 * extent_x - cell_fraction * cell_width
    return BeltView(
        cloud_water=cloud_water[cell_indices],
        box=Box(
            lower_corner=(lower_x, -0.5 * extent_y, 0.0),
            upper_corner=(lower_x + num_view_cells * cell_width, 0.5 * extent_y, extent_z),
        ),
    )


def fade_view(
    view: BeltView,
    *,
    belt: Belt,
    end_width: float,
    edge_width: float,
) -> BeltView:
    """
    Take water away near the outside of the view, so that clouds grow in at one end of the belt and shrink at the other.

    This happens within `end_width` of the two ends, and within `edge_width` of the two long sides, both in m.
    """
    side_weights: list[FloatArray] = []
    for axis_index, (param_name, fade_width) in enumerate((("end_width", end_width), ("edge_width", edge_width))):
        extent = belt.view_domain.extents[axis_index]
        cell_width = belt.view_domain.cell_widths[axis_index]
        if not 0.0 < fade_width <= 0.5 * extent:
            raise ValueError(
                f"`{param_name}` must be above 0 and at most half of the view, {0.5 * extent} m; got {fade_width}.",
            )
        cell_indices = numpy.arange(view.cloud_water.shape[axis_index], dtype=numpy.float64)
        cell_centers: FloatArray = numpy.asarray(
            view.box.lower_corner[axis_index] + cell_width * (cell_indices + 0.5),
            dtype=numpy.float64,
        )
        side_weights.append(
            show_grown_clouds.compute_side_weights(
                0.5 * (extent - cell_width) - numpy.abs(cell_centers),
                edge_width=fade_width,
            ),
        )
    return BeltView(
        cloud_water=show_grown_clouds.wear_down_sides(
            view.cloud_water,
            side_weights_x=side_weights[0],
            side_weights_y=side_weights[1],
            removed_water=MAX_CLOUD_WATER,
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
    - `end_width`, `edge_width`:
        In m; see `fade_view`. The ends are wider, because clouds move through them.
    """

    clouds: CloudAppearance = CloudAppearance()
    landscape: Landscape = Landscape()
    end_width: float = 1800.0
    edge_width: float = 600.0


def make_belt_scene(
    cloud_water: FloatArray,
    *,
    belt: Belt,
    time: float,
    atmosphere: Atmosphere,
    appearance: BeltAppearance,
) -> LandscapeScene:
    """Show the part of the ring that is in view at `time`, above the land that has come into view by then."""
    view = fade_view(
        take_view(
            cloud_water,
            belt=belt,
            time=time,
        ),
        belt=belt,
        end_width=appearance.end_width,
        edge_width=appearance.edge_width,
    )
    extent_x, extent_y, extent_z = belt.view_domain.extents
    return LandscapeScene(
        clouds=show_grown_clouds.make_quick_scene(
            view.cloud_water,
            atmosphere=atmosphere,
            appearance=appearance.clouds,
            box=view.box,
        ),
        land=make_landscapes.make_land(
            appearance.landscape,
            box=Box(
                lower_corner=(-0.5 * extent_x, -0.5 * extent_y, 0.0),
                upper_corner=(0.5 * extent_x, 0.5 * extent_y, extent_z),
            ),
            passed_distance=belt.speed * time,
        ),
    )


## } MODULE
