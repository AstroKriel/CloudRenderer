## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer.cloud_types import Cloud

##
## === GLOBAL PARAMS
##

## a fixed number of droplets has a total surface area that goes as their total volume to this power
SURFACE_EXPONENT: float = 2.0 / 3.0

##
## === DATA TYPES
##


@dataclass(frozen=True)
class CumulusShape:
    """
    The size and strength of a fair-weather cumulus; lengths are in metres.

    Fields
    ---
    - `base_height_m`:
        Where rising air has cooled enough for water to condense, so the bottom is flat.

    - `max_extinction_per_m`:
        The extinction at the very top, in 1/m.

    - `raggedness`:
        How deeply the noise eats into the smooth shape, as a fraction of a puff.
    """

    base_height_m: float = 600.0
    thickness_m: float = 1200.0
    radius_m: float = 900.0
    num_puffs: int = 40
    max_extinction_per_m: float = 0.08
    raggedness: float = 0.9

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "base_height_m",
                "max_extinction_per_m",
                "raggedness",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=True,
            )
        for param_name in (
                "thickness_m",
                "radius_m",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )
        validate_types.ensure_finite_int(
            param=self.num_puffs,
            param_name="num_puffs",
            require_positive=True,
            allow_zero=False,
        )


##
## === CELLULAR NOISE
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_nearest_distances(
    num_cells: tuple[int, int, int],
    points_per_cell: float,
    feature_points: NDArray[numpy.float64],
) -> NDArray[numpy.float64]:
    """Compute the distance from each cell to its nearest feature point, in units of the spacing between points."""
    num_features = feature_points.shape[0]
    distances = numpy.empty(num_cells)
    for index_x in numba.prange(num_cells[0]):
        for index_y in range(num_cells[1]):
            for index_z in range(num_cells[2]):
                x = (index_x + 0.5) * points_per_cell
                y = (index_y + 0.5) * points_per_cell
                z = (index_z + 0.5) * points_per_cell
                min_squared_distance = numpy.inf
                ## there is one point in each unit cube, so the nearest is in this cube or one next to it
                for cube_x in range(int(x) - 1, int(x) + 2):
                    for cube_y in range(int(y) - 1, int(y) + 2):
                        for cube_z in range(int(z) - 1, int(z) + 2):
                            offset = feature_points[
                                cube_x % num_features,
                                cube_y % num_features,
                                cube_z % num_features,
                            ]
                            squared_distance = (
                                (cube_x + offset[0] - x)**2 + (cube_y + offset[1] - y)**2 +
                                (cube_z + offset[2] - z)**2
                            )
                            min_squared_distance = min(min_squared_distance, squared_distance)
                distances[index_x, index_y, index_z] = numpy.sqrt(min_squared_distance)
    return distances


def generate_worley_noise(
    *,
    num_cells: tuple[int, int, int],
    cells_per_point: float,
    num_layers: int,
    seed: int,
) -> FloatArray:
    """
    Generate Worley noise, which looks like packed round billows, between 0 and 1; see Worley (1996), Proc. SIGGRAPH '96, 291.

    One minus the distance to the nearest random point makes a round lump about each point. Each further layer has lumps half the size and half as strong, which gives small bumps on large ones.
    """
    random_generator = numpy.random.default_rng(seed)
    summed_noise = numpy.zeros(num_cells)
    summed_weight = 0.0
    for layer_index in range(num_layers):
        layer_weight = 0.5**layer_index
        nearest_distances = _compute_nearest_distances(
            num_cells=num_cells,
            points_per_cell=2.0**layer_index / cells_per_point,
            feature_points=random_generator.uniform(size=(16, 16, 16, 3)),
        )
        summed_noise += layer_weight * numpy.clip(1.0 - nearest_distances, 0.0, 1.0)
        summed_weight += layer_weight
    return summed_noise / summed_weight


##
## === CUMULUS
##


def _compute_puff_depths(
    *,
    cell_centers_m: tuple[NDArray[Any], NDArray[Any], NDArray[Any]],
    cumulus_shape: CumulusShape,
    seed: int,
) -> FloatArray:
    """Compute how deep each cell is inside a heap of overlapping balls: 1 at a centre, 0 on an edge, and less outside."""
    random_generator = numpy.random.default_rng(seed)
    x_positions, y_positions, z_positions = cell_centers_m
    puff_depths = numpy.full(x_positions.shape, -numpy.inf)
    for _ in range(cumulus_shape.num_puffs):
        ## the heap is narrower, and its balls are smaller, towards the top
        height_fraction = random_generator.uniform(0.0, 0.8)**1.5
        base_puff_radius = cumulus_shape.radius_m * random_generator.uniform(0.25, 0.5)
        puff_radius = base_puff_radius * (1.0 - 0.5 * height_fraction)
        max_offset = (cumulus_shape.radius_m - puff_radius) * (1.0 - 0.7 * height_fraction)
        offset = max_offset * numpy.sqrt(random_generator.uniform())
        angle = random_generator.uniform(0.0, 2.0 * numpy.pi)
        distances = numpy.sqrt(
            (x_positions - offset * numpy.cos(angle))**2 + (y_positions - offset * numpy.sin(angle))**2 +
            (z_positions - cumulus_shape.base_height_m - height_fraction * cumulus_shape.thickness_m)**2,
        )
        puff_depths = numpy.maximum(puff_depths, 1.0 - distances / puff_radius)
    return puff_depths


def generate_cumulus(
    *,
    cumulus_shape: CumulusShape,
    cell_width_m: float,
    seed: int,
) -> Cloud:
    """Generate a still cumulus by letting noise eat into a heap of balls that sits on a flat base."""
    half_width = 1.3 * cumulus_shape.radius_m
    height = cumulus_shape.base_height_m + 1.4 * cumulus_shape.thickness_m
    lower_z_m = cumulus_shape.base_height_m - 4.0 * cell_width_m
    num_cells_x = int(numpy.ceil(2.0 * half_width / cell_width_m))
    num_cells_z = int(numpy.ceil((height - lower_z_m) / cell_width_m))
    num_cells = (num_cells_x, num_cells_x, num_cells_z)
    centers_x = (numpy.arange(num_cells_x) + 0.5) * cell_width_m - 0.5 * num_cells_x * cell_width_m
    centers_z = lower_z_m + (numpy.arange(num_cells_z) + 0.5) * cell_width_m
    x_positions, y_positions, z_positions = numpy.meshgrid(
        centers_x,
        centers_x,
        centers_z,
        indexing="ij",
    )
    puff_depths = _compute_puff_depths(
        cell_centers_m=(x_positions, y_positions, z_positions),
        cumulus_shape=cumulus_shape,
        seed=seed,
    )
    worley_noise = generate_worley_noise(
        num_cells=num_cells,
        cells_per_point=0.35 * cumulus_shape.radius_m / cell_width_m,
        num_layers=5,
        seed=seed + 1,
    )
    cloud_depths = puff_depths - cumulus_shape.raggedness * (1.0 - worley_noise) + 0.35
    ## rising air keeps cooling, so there is more liquid water higher up
    height_fractions = numpy.clip(
        (z_positions - cumulus_shape.base_height_m) / cumulus_shape.thickness_m,
        0.0,
        1.0,
    )
    edge_factors = numpy.clip(8.0 * cloud_depths, 0.0, 1.0)
    extinctions_per_m = cumulus_shape.max_extinction_per_m * height_fractions**SURFACE_EXPONENT * edge_factors
    return Cloud(
        extinctions_per_m=extinctions_per_m,
        box=Box(
            lower_corner=(-0.5 * num_cells_x * cell_width_m, -0.5 * num_cells_x * cell_width_m, lower_z_m),
            upper_corner=(
                0.5 * num_cells_x * cell_width_m,
                0.5 * num_cells_x * cell_width_m,
                lower_z_m + num_cells_z * cell_width_m,
            ),
        ),
    )


## } MODULE
