## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from hlidskjalf.vector_operators import Vector

##
## === ONE LINE OF CELLS
##


@numba.njit(error_model="numpy")
def _spread_along_line(
    squared_distances: NDArray[numpy.float64],
    cell_width: float,
    hull_indices: NDArray[numpy.int64],
    hull_starts: NDArray[numpy.float64],
) -> None:
    """
    Replace each value with the least of `squared_distances[j] + (cell_width * (i - j))^2` over all cells `j` of the line.

    Each cell gives a parabola, and the answer is the lowest one at every cell. Going along the line once is enough to find which parabolas are lowest somewhere, and from where on (Felzenszwalb & Huttenlocher 2012, Theory Comput. 8, 415). The last two arguments are room to work in, one longer than the line.
    """
    num_cells = squared_distances.shape[0]
    num_parabolas = 0
    for cell_index in range(num_cells):
        if squared_distances[cell_index] == numpy.inf:
            continue
        height = squared_distances[cell_index] / cell_width**2 + cell_index**2
        start = -numpy.inf
        while num_parabolas > 0:
            last_index = hull_indices[num_parabolas - 1]
            last_height = squared_distances[last_index] / cell_width**2 + last_index**2
            ## the new parabola is the lower one from here on
            start = (height - last_height) / (2.0 * (cell_index - last_index))
            if start > hull_starts[num_parabolas - 1]:
                break
            num_parabolas -= 1
            start = -numpy.inf
        hull_indices[num_parabolas] = cell_index
        hull_starts[num_parabolas] = start
        num_parabolas += 1
    if num_parabolas == 0:
        return
    ## the parabolas are read from the old values, so the new ones need a place of their own
    old_values = squared_distances.copy()
    hull_starts[num_parabolas] = numpy.inf
    parabola_index = 0
    for cell_index in range(num_cells):
        while hull_starts[parabola_index + 1] < cell_index:
            parabola_index += 1
        nearest_index = hull_indices[parabola_index]
        squared_distances[cell_index] = (
            old_values[nearest_index] + (cell_width * (cell_index - nearest_index))**2
        )


##
## === ALL CELLS
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def compute_distances_to_cells(
    is_target: NDArray[numpy.bool_],
    cell_widths: Vector,
) -> NDArray[numpy.float64]:
    """
    Compute the distance from the centre of each cell to the centre of the nearest target; infinite if there is none.

    The squares of the distances along x, y, and z add up, so one axis can be done after the other. This gives the same as `scipy.ndimage.distance_transform_edt`, which uses a single core.
    """
    num_cells_x, num_cells_y, num_cells_z = is_target.shape
    squared_distances = numpy.where(is_target, 0.0, numpy.inf)
    for index_x in numba.prange(num_cells_x):
        num_longest = max(num_cells_y, num_cells_z)
        hull_indices = numpy.empty(num_longest + 1, dtype=numpy.int64)
        hull_starts = numpy.empty(num_longest + 1)
        for index_y in range(num_cells_y):
            _spread_along_line(squared_distances[index_x, index_y], cell_widths[2], hull_indices, hull_starts)
        for index_z in range(num_cells_z):
            line = squared_distances[index_x, :, index_z].copy()
            _spread_along_line(line, cell_widths[1], hull_indices, hull_starts)
            squared_distances[index_x, :, index_z] = line
    for index_y in numba.prange(num_cells_y):
        hull_indices = numpy.empty(num_cells_x + 1, dtype=numpy.int64)
        hull_starts = numpy.empty(num_cells_x + 1)
        for index_z in range(num_cells_z):
            line = squared_distances[:, index_y, index_z].copy()
            _spread_along_line(line, cell_widths[0], hull_indices, hull_starts)
            squared_distances[:, index_y, index_z] = line
    return numpy.sqrt(squared_distances)


## } MODULE
