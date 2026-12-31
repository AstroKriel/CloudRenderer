## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import NamedTuple

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from hlidskjalf import vector_operators
from hlidskjalf.scenes.volumes import interpolate_grids
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import compute_phase_functions, measure_distances
from cloud_renderer.cloud_types import Cloud

##
## === DATA TYPES
##


class CloudGrids(NamedTuple):
    """
    A cloud, in a form that compiled loops can read.

    Fields
    ---
    - `clear_distances_m`:
        How far a ray can go from anywhere in each cell without meeting any cloud, in metres; 0 in and next to cloud.
    """

    extinctions_per_m: NDArray[numpy.float64]
    clear_distances_m: NDArray[numpy.float64]
    lower_x_m: float
    lower_y_m: float
    lower_z_m: float
    cell_width_x_m: float
    cell_width_y_m: float
    cell_width_z_m: float


##
## === GRIDS THAT RAYS READ
##


def generate_cloud_grids(
    cloud: Cloud,
) -> CloudGrids:
    """Measure the clear air around a cloud, so that rays can jump across it as they do towards a fractal."""
    ## interpolation spreads cloud by up to one cell diagonal, and a ray starts up to half of one from a cell centre
    cell_diagonal = float(numpy.linalg.norm(cloud.cell_widths_m))
    is_cloudy = cloud.extinctions_per_m > 0.0
    has_cloud = bool(numpy.any(is_cloudy))
    if has_cloud:
        center_distances = measure_distances.compute_distances_to_cells(
            is_cloudy,
            cloud.cell_widths_m,
        )
        clear_distances_m = numpy.maximum(center_distances - 1.5 * cell_diagonal, 0.0)
    else:
        box_lengths = numpy.array(cloud.box.upper_corner) - numpy.array(cloud.box.lower_corner)
        clear_distances_m = numpy.full(cloud.extinctions_per_m.shape, float(numpy.linalg.norm(box_lengths)))
    return CloudGrids(
        extinctions_per_m=cloud.extinctions_per_m.astype(numpy.float64),
        clear_distances_m=clear_distances_m,
        lower_x_m=cloud.box.lower_corner[0],
        lower_y_m=cloud.box.lower_corner[1],
        lower_z_m=cloud.box.lower_corner[2],
        cell_width_x_m=cloud.cell_widths_m[0],
        cell_width_y_m=cloud.cell_widths_m[1],
        cell_width_z_m=cloud.cell_widths_m[2],
    )


##
## === READING THE GRIDS
##


@numba.njit(error_model="numpy")
def interpolate_at_point(
    values: NDArray[numpy.float64],
    point: Vector,
    cloud_grids: CloudGrids,
) -> float:
    """Interpolate values that sit on the same cells as the cloud."""
    return interpolate_grids.interpolate_values(
        values,
        (point[0] - cloud_grids.lower_x_m) / cloud_grids.cell_width_x_m - 0.5,
        (point[1] - cloud_grids.lower_y_m) / cloud_grids.cell_width_y_m - 0.5,
        (point[2] - cloud_grids.lower_z_m) / cloud_grids.cell_width_z_m - 0.5,
    )


@numba.njit(error_model="numpy")
def get_clear_distance(
    point: Vector,
    cloud_grids: CloudGrids,
) -> float:
    """Get how far a ray can jump from a point; -1 if the point is outside the grid."""
    index_x = int(numpy.floor((point[0] - cloud_grids.lower_x_m) / cloud_grids.cell_width_x_m))
    index_y = int(numpy.floor((point[1] - cloud_grids.lower_y_m) / cloud_grids.cell_width_y_m))
    index_z = int(numpy.floor((point[2] - cloud_grids.lower_z_m) / cloud_grids.cell_width_z_m))
    num_cells_x, num_cells_y, num_cells_z = cloud_grids.clear_distances_m.shape
    if not (0 <= index_x < num_cells_x and 0 <= index_y < num_cells_y and 0 <= index_z < num_cells_z):
        return -1.0
    return cloud_grids.clear_distances_m[index_x, index_y, index_z]


##
## === LIGHT THAT REACHES EACH CELL
##


@numba.njit(error_model="numpy")
def _compute_grid_interval(
    point: Vector,
    direction: Vector,
    cloud_grids: CloudGrids,
) -> tuple[float, float]:
    """Compute where light that leaves a point in one direction enters and leaves the grid; it misses if it leaves first."""
    num_cells_x, num_cells_y, num_cells_z = cloud_grids.extinctions_per_m.shape
    lower_corner = (cloud_grids.lower_x_m, cloud_grids.lower_y_m, cloud_grids.lower_z_m)
    box_lengths = (
        num_cells_x * cloud_grids.cell_width_x_m,
        num_cells_y * cloud_grids.cell_width_y_m,
        num_cells_z * cloud_grids.cell_width_z_m,
    )
    enter_distance = 0.0
    exit_distance = numpy.inf
    for axis_index in range(3):
        lower_gap = lower_corner[axis_index] - point[axis_index]
        upper_gap = lower_corner[axis_index] + box_lengths[axis_index] - point[axis_index]
        if direction[axis_index] > 0.0:
            enter_distance = max(enter_distance, lower_gap / direction[axis_index])
            exit_distance = min(exit_distance, upper_gap / direction[axis_index])
        elif direction[axis_index] < 0.0:
            enter_distance = max(enter_distance, upper_gap / direction[axis_index])
            exit_distance = min(exit_distance, lower_gap / direction[axis_index])
        elif lower_gap > 0.0 or upper_gap < 0.0:
            ## it runs alongside the grid
            exit_distance = 0.0
    return enter_distance, exit_distance


@numba.njit(error_model="numpy")
def _compute_optical_depth(
    point: Vector,
    direction: Vector,
    cloud_grids: CloudGrids,
) -> float:
    """Compute the optical depth from a point, inside the grid or not, to where light leaves the grid."""
    step_length = min(cloud_grids.cell_width_x_m, cloud_grids.cell_width_y_m, cloud_grids.cell_width_z_m)
    enter_distance, exit_distance = _compute_grid_interval(point, direction, cloud_grids)
    remaining_distance = exit_distance - enter_distance
    point = vector_operators.add_scaled_vector(point, direction, enter_distance)
    optical_depth = 0.0
    while remaining_distance > 0.0:
        step_size = get_clear_distance(point, cloud_grids)
        if step_size <= step_length:
            ## stop at the edge, so that nothing beyond it is counted
            step_size = min(step_length, remaining_distance)
            middle_point = vector_operators.add_scaled_vector(point, direction, 0.5 * step_size)
            optical_depth += step_size * interpolate_at_point(
                cloud_grids.extinctions_per_m,
                middle_point,
                cloud_grids,
            )
        point = vector_operators.add_scaled_vector(point, direction, step_size)
        remaining_distance -= step_size
    return optical_depth


@numba.njit(error_model="numpy")
def _is_next_to_cloud(
    index_x: int,
    index_y: int,
    index_z: int,
    cloud_grids: CloudGrids,
) -> bool:
    """Check whether a cell, or any of the 26 around it, holds cloud."""
    ## most cells are far from any cloud, and this is quicker to look up
    if cloud_grids.clear_distances_m[index_x, index_y, index_z] > 0.0:
        return False
    num_cells_x, num_cells_y, num_cells_z = cloud_grids.extinctions_per_m.shape
    for near_x in range(max(index_x - 1, 0), min(index_x + 2, num_cells_x)):
        for near_y in range(max(index_y - 1, 0), min(index_y + 2, num_cells_y)):
            for near_z in range(max(index_z - 1, 0), min(index_z + 2, num_cells_z)):
                if cloud_grids.extinctions_per_m[near_x, near_y, near_z] > 0.0:
                    return True
    return False


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def compute_optical_depths(
    direction: Vector,
    cloud_grids: CloudGrids,
) -> NDArray[numpy.float64]:
    """
    Compute the optical depth from the centre of each cell in or next to cloud to the edge of the grid, along one direction; 0 for the other cells.

    Every ray needs to know how much light from the source reaches the points it passes. Working that out once for each cell is far cheaper than sending a second ray towards the source from every point. Only cloud scatters light, and interpolation reads no further than the next cell, so the other cells are never needed.
    """
    num_cells_x, num_cells_y, num_cells_z = cloud_grids.extinctions_per_m.shape
    optical_depths = numpy.zeros((num_cells_x, num_cells_y, num_cells_z))
    ## clouds are in few of the columns, so cores that each had a fixed share of the grid would wait for each other
    cell_indices = [
        (_index_x, _index_y, _index_z)
        for _index_x in range(num_cells_x)
        for _index_y in range(num_cells_y)
        for _index_z in range(num_cells_z)
        if _is_next_to_cloud(_index_x, _index_y, _index_z, cloud_grids)
    ]
    for list_index in numba.prange(len(cell_indices)):
        index_x, index_y, index_z = cell_indices[list_index]
        point = (
            cloud_grids.lower_x_m + (index_x + 0.5) * cloud_grids.cell_width_x_m,
            cloud_grids.lower_y_m + (index_y + 0.5) * cloud_grids.cell_width_y_m,
            cloud_grids.lower_z_m + (index_z + 0.5) * cloud_grids.cell_width_z_m,
        )
        optical_depths[index_x, index_y, index_z] = _compute_optical_depth(point, direction, cloud_grids)
    return optical_depths


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def compute_light_fractions(
    points: NDArray[numpy.float64],
    direction: Vector,
    cloud_grids: CloudGrids,
    asymmetry: float,
) -> NDArray[numpy.float64]:
    """Compute the fraction of light from a distant source that the cloud lets through to each point, which may be outside the grid; shape (num_points,)."""
    num_points = points.shape[0]
    light_fractions = numpy.empty(num_points)
    for point_index in numba.prange(num_points):
        optical_depth = _compute_optical_depth(
            (points[point_index, 0], points[point_index, 1], points[point_index, 2]),
            direction,
            cloud_grids,
        )
        light_fractions[point_index] = compute_phase_functions.compute_diffuse_fraction(
            optical_depth,
            asymmetry,
        )
    return light_fractions


## } MODULE
