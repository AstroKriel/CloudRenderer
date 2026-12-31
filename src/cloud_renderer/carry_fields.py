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
from cloud_renderer.grid_types import AirArray
from cloud_renderer.make_atmospheres import DensityProfile

##
## === FLUXES
##


@numba.njit(error_model="numpy")
def _limit_slope(
    difference_below: float,
    difference_above: float,
) -> float:
    """Choose the slope inside a cell; zero at a peak or a trough, so that no new ones appear (monotonised central)."""
    is_peak_or_trough = difference_below * difference_above <= 0.0
    if is_peak_or_trough:
        return 0.0
    else:
        slope_magn = min(
            2.0 * abs(difference_below),
            2.0 * abs(difference_above),
            0.5 * abs(difference_below + difference_above),
        )
        if difference_below < 0.0:
            return -slope_magn
        else:
            return slope_magn


@numba.njit(error_model="numpy")
def _compute_flux(
    velocity_m_per_s: float,
    values: tuple[float, float, float, float],
) -> float:
    """Compute the flux through a face that sits between the second and the third of four cells in a row."""
    if velocity_m_per_s >= 0.0:
        slope = _limit_slope(values[1] - values[0], values[2] - values[1])
        return velocity_m_per_s * (values[1] + 0.5 * slope)
    else:
        slope = _limit_slope(values[2] - values[1], values[3] - values[2])
        return velocity_m_per_s * (values[2] - 0.5 * slope)


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,  # safe here, see `combine_grids.py`
)
def compute_carrying_rates(
    values: AirArray,
    face_velocities_x: AirArray,
    face_velocities_y: AirArray,
    face_velocities_z: AirArray,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> AirArray:
    """
    Compute how fast each cell gains or loses a quantity that the flow carries along.

    What leaves one cell enters the next, so the total over all of the air is conserved to rounding error. `values` is an amount per kg of air, and the same flow carries more air where that is denser. Face `i` is on the lower side of cell `i`. The sides are periodic; the vertical faces include the top one, so there is one more of them than there are cells.
    """
    num_cells_x, num_cells_y, num_cells_z = values.shape
    rates = numpy.empty_like(values)
    typed_width_x = values.dtype.type(cell_widths_m[0])
    typed_width_y = values.dtype.type(cell_widths_m[1])
    typed_width_z = values.dtype.type(cell_widths_m[2])
    for index_x in numba.prange(num_cells_x):
        left_x, far_left_x = index_x - 1, index_x - 2
        right_x, far_right_x = (index_x + 1) % num_cells_x, (index_x + 2) % num_cells_x
        for index_y in range(num_cells_y):
            left_y, far_left_y = (index_y - 1) % num_cells_y, (index_y - 2) % num_cells_y
            right_y, far_right_y = (index_y + 1) % num_cells_y, (index_y + 2) % num_cells_y
            ## nothing passes through the ground
            flux_below = 0.0
            for index_z in range(num_cells_z):
                value = values[index_x, index_y, index_z]
                near_left = values[left_x, index_y, index_z]
                near_right = values[right_x, index_y, index_z]
                net_outflow_x = _compute_flux(
                    face_velocities_x[right_x, index_y, index_z],
                    (near_left, value, near_right, values[far_right_x, index_y, index_z]),
                ) - _compute_flux(
                    face_velocities_x[index_x, index_y, index_z],
                    (values[far_left_x, index_y, index_z], near_left, value, near_right),
                )
                near_left = values[index_x, left_y, index_z]
                near_right = values[index_x, right_y, index_z]
                net_outflow_y = _compute_flux(
                    face_velocities_y[index_x, right_y, index_z],
                    (near_left, value, near_right, values[index_x, far_right_y, index_z]),
                ) - _compute_flux(
                    face_velocities_y[index_x, index_y, index_z],
                    (values[index_x, far_left_y, index_z], near_left, value, near_right),
                )
                ## there is nothing beyond the ground and the top, so repeat the last cell
                flux_above = density_profile.faces_kg_per_m3[index_z + 1] * _compute_flux(
                    face_velocities_z[index_x, index_y, index_z + 1],
                    (
                        values[index_x, index_y, max(index_z - 1, 0)],
                        value,
                        values[index_x, index_y, min(index_z + 1, num_cells_z - 1)],
                        values[index_x, index_y, min(index_z + 2, num_cells_z - 1)],
                    ),
                )
                rates[index_x, index_y, index_z] = -(
                    net_outflow_x / typed_width_x + net_outflow_y / typed_width_y +
                    (flux_above - flux_below) / (typed_width_z * density_profile.cells_kg_per_m3[index_z])
                )
                flux_below = flux_above
    return rates


## } MODULE
