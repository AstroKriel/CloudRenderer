## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy
from numpy.typing import NDArray

##
## === FLUXES
##


@numba.njit(error_model="numpy")
def _limit_slope(
    difference_below: float,
    difference_above: float,
) -> float:
    """Choose the slope inside a cell; zero at a peak or a trough, so that no new ones appear (monotonised central)."""
    if difference_below * difference_above <= 0.0:
        return 0.0
    slope_magn = min(
        2.0 * abs(difference_below),
        2.0 * abs(difference_above),
        0.5 * abs(difference_below + difference_above),
    )
    if difference_below < 0.0:
        return -slope_magn
    return slope_magn


@numba.njit(error_model="numpy")
def _compute_flux(
    velocity: float,
    values: tuple[float, float, float, float],
) -> float:
    """Compute the flux through a face that sits between the second and the third of four cells in a row."""
    if velocity >= 0.0:
        slope = _limit_slope(values[1] - values[0], values[2] - values[1])
        return velocity * (values[1] + 0.5 * slope)
    slope = _limit_slope(values[2] - values[1], values[3] - values[2])
    return velocity * (values[2] - 0.5 * slope)


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,  # safe here, see `combine_grids.py`
)
def compute_carrying_rates(
    values: NDArray[numpy.float64],
    face_velocities_x: NDArray[numpy.float64],
    face_velocities_y: NDArray[numpy.float64],
    face_velocities_z: NDArray[numpy.float64],
    cell_width: float,
) -> NDArray[numpy.float64]:
    """
    Compute how fast each cell gains or loses a quantity that the flow carries along.

    What leaves one cell enters the next, so the total is conserved to rounding error. Face `i` is on the lower side of cell `i`. The sides are periodic; the vertical faces include the top one, so there is one more of them than there are cells.
    """
    num_cells_x, num_cells_y, num_cells_z = values.shape
    rates = numpy.empty((num_cells_x, num_cells_y, num_cells_z))
    for index_x in numba.prange(num_cells_x):
        left_x, left_xx = index_x - 1, index_x - 2
        right_x, right_xx = (index_x + 1) % num_cells_x, (index_x + 2) % num_cells_x
        for index_y in range(num_cells_y):
            left_y, left_yy = (index_y - 1) % num_cells_y, (index_y - 2) % num_cells_y
            right_y, right_yy = (index_y + 1) % num_cells_y, (index_y + 2) % num_cells_y
            ## nothing passes through the ground
            flux_below = 0.0
            for index_z in range(num_cells_z):
                value = values[index_x, index_y, index_z]
                near_left = values[left_x, index_y, index_z]
                near_right = values[right_x, index_y, index_z]
                net_outflow = _compute_flux(
                    face_velocities_x[right_x, index_y, index_z],
                    (near_left, value, near_right, values[right_xx, index_y, index_z]),
                ) - _compute_flux(
                    face_velocities_x[index_x, index_y, index_z],
                    (values[left_xx, index_y, index_z], near_left, value, near_right),
                )
                near_left = values[index_x, left_y, index_z]
                near_right = values[index_x, right_y, index_z]
                net_outflow += _compute_flux(
                    face_velocities_y[index_x, right_y, index_z],
                    (near_left, value, near_right, values[index_x, right_yy, index_z]),
                ) - _compute_flux(
                    face_velocities_y[index_x, index_y, index_z],
                    (values[index_x, left_yy, index_z], near_left, value, near_right),
                )
                ## there is nothing beyond the ground and the lid, so repeat the last cell
                flux_above = _compute_flux(
                    face_velocities_z[index_x, index_y, index_z + 1],
                    (
                        values[index_x, index_y, max(index_z - 1, 0)],
                        value,
                        values[index_x, index_y, min(index_z + 1, num_cells_z - 1)],
                        values[index_x, index_y, min(index_z + 2, num_cells_z - 1)],
                    ),
                )
                net_outflow += flux_above - flux_below
                flux_below = flux_above
                rates[index_x, index_y, index_z] = -net_outflow / cell_width
    return rates


## } MODULE
