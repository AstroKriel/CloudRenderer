## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer import generate_landscapes, show_grown_clouds
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.generate_landscapes import Landscape
from cloud_renderer.landscape_scene import LandscapeScene
from cloud_renderer.rolling_domain_types import RollingDomain
from cloud_renderer.show_grown_clouds import CloudAppearance

##
## === GLOBAL PARAMS
##

## more than a cloud holds, in kg per kg of air: the thickest cloud in 3 hours of `CUMULUS_MEDIOCRIS` and of `CUMULUS_CONGESTUS` had
## 5.8e-3. The most in the clouds of the moment would do too, but it jumps, and then the ends of the view flicker
MAX_CLOUD_WATER_KG_PER_KG: float = 7e-3

##
## === DATA TYPES
##


@dataclass(frozen=True)
class RollingView:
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


def extract_view(
    cloud_water_kg_per_kg: FloatArray,
    *,
    rolling_domain: RollingDomain,
    sim_time_s: float,
) -> RollingView:
    """Cut out the part of the ring that is in view at `sim_time_s`."""
    if cloud_water_kg_per_kg.shape != rolling_domain.air_domain.num_cells:
        raise ValueError(
            f"`cloud_water_kg_per_kg` must cover the whole ring, with shape {rolling_domain.air_domain.num_cells}; got"
            f" {cloud_water_kg_per_kg.shape}.",
        )
    extent_x_m, extent_y_m, extent_z_m = rolling_domain.view_domain.extents_m
    cell_width_m = rolling_domain.view_domain.cell_widths_m[0]
    num_view_cells = rolling_domain.view_domain.num_cells[0] + 1
    num_passed_cells, cell_fraction = divmod(rolling_domain.speed_m_per_s * sim_time_s / cell_width_m, 1.0)
    cell_indices = (int(num_passed_cells) + numpy.arange(num_view_cells)) % cloud_water_kg_per_kg.shape[0]
    lower_x_m = -0.5 * extent_x_m - cell_fraction * cell_width_m
    return RollingView(
        cloud_water_kg_per_kg=cloud_water_kg_per_kg[cell_indices],
        box=Box(
            lower_corner=(lower_x_m, -0.5 * extent_y_m, 0.0),
            upper_corner=(lower_x_m + num_view_cells * cell_width_m, 0.5 * extent_y_m, extent_z_m),
        ),
    )


def fade_view(
    rolling_view: RollingView,
    *,
    rolling_domain: RollingDomain,
    end_fade_width_m: float,
    side_fade_width_m: float,
) -> RollingView:
    """
    Take water away near the outside of the view, so that clouds grow in at one end of the scene and shrink at the other.

    This happens within `end_fade_width_m` of the two ends, and within `side_fade_width_m` of the two long sides, both in m.
    """
    side_weights: list[FloatArray] = []
    for axis_index, (param_name, fade_width_m) in enumerate(
        (("end_fade_width_m", end_fade_width_m), ("side_fade_width_m", side_fade_width_m)), ):
        extent = rolling_domain.view_domain.extents_m[axis_index]
        cell_width_m = rolling_domain.view_domain.cell_widths_m[axis_index]
        validate_types.ensure_in_bounds(
            param=fade_width_m,
            param_name=param_name,
            min_value=0.0,
            max_value=0.5 * extent,
            include_min=False,
        )
        cell_indices = numpy.arange(rolling_view.cloud_water_kg_per_kg.shape[axis_index], dtype=numpy.float64)
        cell_centers_m: FloatArray = numpy.asarray(
            rolling_view.box.lower_corner[axis_index] + cell_width_m * (cell_indices + 0.5),
            dtype=numpy.float64,
        )
        side_weights.append(
            show_grown_clouds.compute_side_weights(
                0.5 * (extent - cell_width_m) - numpy.abs(cell_centers_m),
                edge_width_m=fade_width_m,
            ),
        )
    return RollingView(
        cloud_water_kg_per_kg=show_grown_clouds.erode_cloud_sides(
            rolling_view.cloud_water_kg_per_kg,
            side_weights_x=side_weights[0],
            side_weights_y=side_weights[1],
            removed_water_kg_per_kg=MAX_CLOUD_WATER_KG_PER_KG,
        ),
        box=rolling_view.box,
    )


##
## === VIEW TO SCENE
##


@dataclass(frozen=True)
class RollingSceneAppearance:
    """
    What changes the picture of a rolling scene but not the air, so that trying other values needs no new simulation.

    Fields
    ---
    - `end_fade_width_m`, `side_fade_width_m`:
        In m; see `fade_view`. The ends are wider, because clouds move through them.
    """

    cloud_appearance: CloudAppearance = CloudAppearance()
    landscape: Landscape = Landscape()
    end_fade_width_m: float = 1800.0
    side_fade_width_m: float = 600.0

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "end_fade_width_m",
                "side_fade_width_m",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )


def create_rolling_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    rolling_domain: RollingDomain,
    sim_time_s: float,
    atmosphere: Atmosphere,
    rolling_scene_appearance: RollingSceneAppearance,
) -> LandscapeScene:
    """Show the part of the ring that is in view at `sim_time_s`, above the landscape that has come into view by then."""
    rolling_view = fade_view(
        extract_view(
            cloud_water_kg_per_kg,
            rolling_domain=rolling_domain,
            sim_time_s=sim_time_s,
        ),
        rolling_domain=rolling_domain,
        end_fade_width_m=rolling_scene_appearance.end_fade_width_m,
        side_fade_width_m=rolling_scene_appearance.side_fade_width_m,
    )
    extent_x_m, extent_y_m, extent_z_m = rolling_domain.view_domain.extents_m
    return LandscapeScene(
        marched_cloud_scene=show_grown_clouds.create_marched_scene(
            rolling_view.cloud_water_kg_per_kg,
            atmosphere=atmosphere,
            cloud_appearance=rolling_scene_appearance.cloud_appearance,
            box=rolling_view.box,
        ),
        landscape_surface=generate_landscapes.generate_landscape_surface(
            rolling_scene_appearance.landscape,
            box=Box(
                lower_corner=(-0.5 * extent_x_m, -0.5 * extent_y_m, 0.0),
                upper_corner=(0.5 * extent_x_m, 0.5 * extent_y_m, extent_z_m),
            ),
            passed_distance_m=rolling_domain.speed_m_per_s * sim_time_s,
        ),
    )


## } MODULE
