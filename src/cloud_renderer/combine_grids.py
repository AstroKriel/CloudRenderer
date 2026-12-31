## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer.generate_atmospheres import DensityProfile
from cloud_renderer.grid_types import AirArray

## These are one-line sums that numpy could do too. Numpy uses one core, and makes a new grid for every step of a
## sum; a compiled loop uses all cores, and goes over the grid once.
##
## Compiling them takes about a second each, so `cache=True` keeps the result for the next run. That is only safe for
## loops that use nothing from other modules: numba compiles again when this file changes, but does not notice others.

##
## === AVERAGES
##


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def average_with_left_x(
    values: AirArray,
) -> AirArray:
    """Average each cell with the one before it along x; the sides are periodic."""
    num_cells_x, num_cells_y, num_cells_z = values.shape
    averages = numpy.empty_like(values)
    for index_x in numba.prange(num_cells_x):
        left_x = index_x - 1
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                averages[
                    index_x,
                    index_y,
                    index_z,
                ] = 0.5 * (values[index_x, index_y, index_z] + values[left_x, index_y, index_z])
    return averages


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def average_with_left_y(
    values: AirArray,
) -> AirArray:
    """Average each cell with the one before it along y; the sides are periodic."""
    num_cells_x, num_cells_y, num_cells_z = values.shape
    averages = numpy.empty_like(values)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            left_y = index_y - 1
            for index_z in range(num_cells_z):
                averages[
                    index_x,
                    index_y,
                    index_z,
                ] = 0.5 * (values[index_x, index_y, index_z] + values[index_x, left_y, index_z])
    return averages


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def average_neighbouring_layers(
    values: AirArray,
    has_still_edges: bool,
) -> AirArray:
    """
    Average each layer with the one below it; there is one more average than there are layers.

    Beyond the lowest and the highest layer, the values are zero with `has_still_edges`, and repeat the edge layer without.
    """
    num_cells_x, num_cells_y, num_layers = values.shape
    averages = numpy.empty((num_cells_x, num_cells_y, num_layers + 1), dtype=values.dtype)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(1, num_layers):
                averages[index_x, index_y, index_z] = 0.5 * (
                    values[index_x, index_y, index_z] + values[index_x, index_y, index_z - 1]
                )
            lowest_value = values[index_x, index_y, 0]
            highest_value = values[index_x, index_y, num_layers - 1]
            if has_still_edges:
                lowest_value *= 0.5
                highest_value *= 0.5
            averages[index_x, index_y, 0] = lowest_value
            averages[index_x, index_y, num_layers] = highest_value
    return averages


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def average_grids(
    first_values: AirArray,
    second_values: AirArray,
) -> AirArray:
    num_cells_x, num_cells_y, num_cells_z = first_values.shape
    averages = numpy.empty_like(first_values)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                averages[index_x, index_y, index_z] = 0.5 * (
                    first_values[index_x, index_y, index_z] + second_values[index_x, index_y, index_z]
                )
    return averages


##
## === CHANGES
##


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def apply_rates(
    values: AirArray,
    rates: AirArray,
    time_step_s: float,
) -> AirArray:
    """Compute `values + time_step_s * rates`."""
    num_cells_x, num_cells_y, num_cells_z = values.shape
    new_values = numpy.empty_like(values)
    ## one 64-bit number would make the whole sum 64-bit
    typed_step = values.dtype.type(time_step_s)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                new_values[index_x, index_y, index_z] = (
                    values[index_x, index_y, index_z] + typed_step * rates[index_x, index_y, index_z]
                )
    return new_values


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,
)
def compute_net_outflow(
    x_faces: AirArray,
    y_faces: AirArray,
    z_faces: AirArray,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> AirArray:
    """Add up the air that leaves each cell through its six faces, per air in the cell; the faces are laid out as in `Velocity`."""
    num_cells_x, num_cells_y, num_cells_z = x_faces.shape
    net_outflow = numpy.empty_like(x_faces)
    typed_width_x = x_faces.dtype.type(cell_widths_m[0])
    typed_width_y = x_faces.dtype.type(cell_widths_m[1])
    typed_width_z = x_faces.dtype.type(cell_widths_m[2])
    for index_x in numba.prange(num_cells_x):
        right_x = (index_x + 1) % num_cells_x
        for index_y in range(num_cells_y):
            right_y = (index_y + 1) % num_cells_y
            for index_z in range(num_cells_z):
                net_outflow[index_x, index_y, index_z] = (
                    (x_faces[right_x, index_y, index_z] - x_faces[index_x, index_y, index_z]) / typed_width_x
                    + (y_faces[index_x, right_y, index_z] - y_faces[index_x, index_y, index_z]) /
                    typed_width_y + (
                        density_profile.faces_kg_per_m3[index_z + 1] * z_faces[index_x, index_y, index_z + 1]
                        - density_profile.faces_kg_per_m3[index_z] * z_faces[index_x, index_y, index_z]
                    ) / (typed_width_z * density_profile.cells_kg_per_m3[index_z])
                )
    return net_outflow


## } MODULE
