## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

from numpy.typing import NDArray

## local
from cloud_renderer import combine_grids
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.generate_atmospheres import DensityProfile
from cloud_renderer.grid_types import AirArray

##
## === GLOBAL PARAMS
##

## layers with less wind than this, in m/s, stay where they are; it moves them by a twentieth of a cell of 100 m in the
## longest step, which is not worth the time that a shift takes
MIN_LAYER_WIND_M_PER_S: float = 0.5

##
## === WIND OF EACH LAYER
##


def compute_layer_winds(
    velocity_m_per_s: Velocity,
) -> AirArray:
    """Compute the average wind along x that moves each layer of cells as a whole, in m/s; 0 where it is too weak to matter."""
    ## add up with 64-bit numbers, because rounding errors pile up in the sum over a whole layer
    average_winds_m_per_s = numpy.mean(
        velocity_m_per_s.x_faces,
        axis=(0, 1),
        dtype=numpy.float64,
    )
    return numpy.where(
        numpy.abs(average_winds_m_per_s) < MIN_LAYER_WIND_M_PER_S,
        0.0,
        average_winds_m_per_s,
    )


def subtract_layer_winds(
    velocity_m_per_s: Velocity,
    *,
    layer_winds_m_per_s: AirArray,
) -> Velocity:
    """Leave only how the flow differs from the wind of its layer; that still piles up no air."""
    x_faces = velocity_m_per_s.x_faces
    return Velocity(
        x_faces=x_faces - layer_winds_m_per_s.astype(x_faces.dtype),
        y_faces=velocity_m_per_s.y_faces,
        z_faces=velocity_m_per_s.z_faces,
    )


##
## === SHIFTING
##


@numba.njit(error_model="numpy")
def _compute_advected_amount(
    values: tuple[float, float, float, float, float],
    fraction: float,
) -> float:
    """
    Compute how much of the middle one of five cells in a row leaves when everything moves up by `fraction` of a cell.

    A parabola inside the cell says where in it the amount sits, as in Colella & Woodward (1984), J. Comput. Phys. 54, 174. It never goes beyond the neighbouring values, so no new peaks or troughs appear.
    """
    far_below, below, value, above, far_above = values
    edge_below = (7.0 * (below + value) - (far_below + above)) / 12.0
    edge_above = (7.0 * (value + above) - (below + far_above)) / 12.0
    rise_below = min(max(edge_below, min(below, value)), max(below, value)) - value
    rise_above = min(max(edge_above, min(value, above)), max(value, above)) - value
    ## flat at a peak or a trough, and never so steep that the parabola overshoots inside the cell; written without
    ## branches, so that the compiler can do several cells at once
    is_flat = rise_below * rise_above >= 0.0
    limited_above = -2.0 * rise_below if abs(rise_above) > 2.0 * abs(rise_below) else rise_above
    limited_below = -2.0 * rise_above if abs(rise_below) > 2.0 * abs(rise_above) else rise_below
    rise_below = 0.0 * value if is_flat else limited_below
    rise_above = 0.0 * value if is_flat else limited_above
    curvature = 3.0 * (rise_below + rise_above)
    return fraction * (
        value + rise_above - 0.5 * fraction *
        (rise_above - rise_below + (1.0 - 2.0 * fraction / 3.0) * curvature)
    )


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _shift_along_x(
    values: AirArray,
    whole_shifts: NDArray[numpy.int64],
    fractions: AirArray,
    lowest_layer: int,
    highest_layer: int,
) -> AirArray:
    """Shift the layers from the lowest to the highest one by whole cells plus a fraction of one, and copy the others."""
    num_cells_x, num_cells_y, _ = values.shape
    advected_amounts = numpy.empty_like(values)
    for index_x in numba.prange(num_cells_x):
        below, far_below = index_x - 1, (index_x - 2) % num_cells_x
        above, far_above = (index_x + 1) % num_cells_x, (index_x + 2) % num_cells_x
        for index_y in range(num_cells_y):
            for index_z in range(lowest_layer, highest_layer + 1):
                advected_amounts[index_x, index_y, index_z] = _compute_advected_amount(
                    (
                        values[far_below, index_y, index_z],
                        values[below, index_y, index_z],
                        values[index_x, index_y, index_z],
                        values[above, index_y, index_z],
                        values[far_above, index_y, index_z],
                    ),
                    fractions[index_z],
                )
    shifted_values = values.copy()
    for index_x in numba.prange(num_cells_x):
        sources_x = (index_x - whole_shifts) % num_cells_x
        for index_y in range(num_cells_y):
            for index_z in range(lowest_layer, highest_layer + 1):
                source_x = sources_x[index_z]
                shifted_values[index_x, index_y, index_z] = (
                    values[source_x, index_y, index_z] - advected_amounts[source_x, index_y, index_z] +
                    advected_amounts[source_x - 1, index_y, index_z]
                )
    return shifted_values


def shift_layers(
    values: AirArray,
    *,
    distances_in_cells: AirArray,
) -> AirArray:
    """
    Move each layer along x as a whole, by its own distance, which may be many cells; the sides are periodic.

    What leaves one cell enters the next, so each layer keeps its total. A whole number of cells changes no value at all.
    """
    moving_layers = numpy.flatnonzero(distances_in_cells)
    if moving_layers.size == 0:
        return values
    else:
        whole_shifts = numpy.floor(distances_in_cells)
        return _shift_along_x(
            values,
            whole_shifts.astype(numpy.int64),
            (distances_in_cells - whole_shifts).astype(values.dtype),
            int(moving_layers[0]),
            int(moving_layers[-1]),
        )


def shift_air(
    flow_fields: FlowFields,
    *,
    layer_winds_m_per_s: AirArray,
    time_step_s: float,
    cell_width_x_m: float,
    density_profile: DensityProfile,
) -> FlowFields:
    """
    Let the wind of each layer advect the air for one step; the clock stays as it is.

    Layers that move apart leave a little more air entering some cells than leaving them, so remove the divergence afterwards.
    """
    cells_per_speed = time_step_s / cell_width_x_m
    layer_distances = cells_per_speed * layer_winds_m_per_s
    ## the faces between two layers move with the air of both, as in `move_air`
    air_flows = (density_profile.cells_kg_per_m3 * layer_winds_m_per_s)[numpy.newaxis, numpy.newaxis, :]
    face_distances = cells_per_speed * combine_grids.average_neighbouring_layers(
        air_flows,
        has_still_edges=False,
    )[0, 0] / density_profile.faces_kg_per_m3
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=shift_layers(flow_fields.velocity_m_per_s.x_faces, distances_in_cells=layer_distances),
            y_faces=shift_layers(flow_fields.velocity_m_per_s.y_faces, distances_in_cells=layer_distances),
            z_faces=shift_layers(flow_fields.velocity_m_per_s.z_faces, distances_in_cells=face_distances),
        ),
        liquid_potential_temperature_k=shift_layers(
            flow_fields.liquid_potential_temperature_k,
            distances_in_cells=layer_distances,
        ),
        total_water_kg_per_kg=shift_layers(
            flow_fields.total_water_kg_per_kg,
            distances_in_cells=layer_distances,
        ),
        sim_time_s=flow_fields.sim_time_s,
    )


## } MODULE
