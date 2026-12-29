## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from dataclasses import dataclass

## third-party
import numba
import numpy
from numpy.typing import NDArray

## personal
from heimdall import validate_types
from hlidskjalf import vector_operators
from hlidskjalf.scene_types import Ball, Box, FloatArray
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

NUM_OCTAVES: int = 6
## raises the land by this fraction of `hill_height`, so that lakes cover less than half of it
LIFT_FRACTION: float = 0.15
## each octave has details about half as wide as the one before, and less than half as high
OCTAVE_FREQUENCY: float = 2.03
OCTAVE_HEIGHT: float = 0.45
## how many heights are worked out across the narrowest side of the land
NUM_SAMPLES_ACROSS: int = 640
## how far down the block of land goes, as a fraction of its narrowest side
BLOCK_DEPTH_FRACTION: float = 0.08

GRASS_COLOR: Vector = (0.10, 0.20, 0.05)
HILLTOP_COLOR: Vector = (0.22, 0.22, 0.09)
ROCK_COLOR: Vector = (0.27, 0.24, 0.20)
SAND_COLOR: Vector = (0.42, 0.36, 0.22)
SHALLOW_WATER_COLOR: Vector = (0.05, 0.20, 0.25)
DEEP_WATER_COLOR: Vector = (0.01, 0.06, 0.16)
EARTH_COLOR: Vector = (0.30, 0.21, 0.14)
## ground turns from grass to rock between these slopes
GRASS_MAX_SLOPE: float = 0.28
ROCK_MIN_SLOPE: float = 0.43

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Landscape:
    """
    Hills and lakes, made from random numbers; only there to look at, since the air does not feel them.

    Fields
    ---
    - `hill_width`:
        The typical distance from one hill to the next, in m.

    - `hill_height`:
        About how high the highest hills are above the water, in m. Keep it well below the clouds, which start at about 700 m.

    - `seed`:
        The same seed always gives the same land.
    """

    hill_width: float = 2600.0
    hill_height: float = 300.0
    seed: int = 0

    def __post_init__(
        self,
    ) -> None:
        for param_name, param in (
            ("hill_width", self.hill_width),
            ("hill_height", self.hill_height),
        ):
            validate_types.ensure_finite_scalar(
                param=param,
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )


##
## === HEIGHTS
##


@numba.njit(error_model="numpy")
def _pick_corner_value(
    index_x: int,
    index_y: int,
    seed: int,
) -> float:
    """Scramble two whole numbers into one between 0 and 1, always the same for the same input."""
    scrambled = (index_x * 374761393 + index_y * 668265263 + seed * 974711) & 0xFFFFFFFF
    scrambled = ((scrambled ^ (scrambled >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((scrambled ^ (scrambled >> 16)) & 0xFFFF) / 0xFFFF


@numba.njit(error_model="numpy")
def _compute_noise(
    x: float,
    y: float,
    seed: int,
) -> float:
    """Blend smoothly between random values, between 0 and 1, on the corners of a grid of unit squares; it never ends."""
    index_x, index_y = math.floor(x), math.floor(y)
    fraction_x, fraction_y = x - index_x, y - index_y
    ## the slope and the curvature are zero at the corners, so the squares do not show
    weight_x = fraction_x**3 * (fraction_x * (6.0 * fraction_x - 15.0) + 10.0)
    weight_y = fraction_y**3 * (fraction_y * (6.0 * fraction_y - 15.0) + 10.0)
    near_value = (
        (1.0 - weight_x) * _pick_corner_value(index_x, index_y, seed) +
        weight_x * _pick_corner_value(index_x + 1, index_y, seed)
    )
    far_value = (
        (1.0 - weight_x) * _pick_corner_value(index_x, index_y + 1, seed) +
        weight_x * _pick_corner_value(index_x + 1, index_y + 1, seed)
    )
    return (1.0 - weight_y) * near_value + weight_y * far_value


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_heights(
    x_values: NDArray[numpy.float64],
    y_values: NDArray[numpy.float64],
    hill_width: float,
    hill_height: float,
    seed: int,
) -> NDArray[numpy.float64]:
    """Add up noise at ever smaller scales; water is at height 0, and what is below it is the bottom of a lake."""
    heights = numpy.empty((x_values.shape[0], y_values.shape[0]))
    for index_x in numba.prange(x_values.shape[0]):
        for index_y in range(y_values.shape[0]):
            height = LIFT_FRACTION * hill_height
            octave_height = 2.0 * hill_height
            frequency = 1.0 / hill_width
            for octave_index in range(NUM_OCTAVES):
                noise = _compute_noise(
                    frequency * x_values[index_x],
                    frequency * y_values[index_y],
                    seed + octave_index,
                )
                height += octave_height * (noise - 0.5)
                octave_height *= OCTAVE_HEIGHT
                frequency *= OCTAVE_FREQUENCY
            heights[index_x, index_y] = height
    return heights


@numba.njit(error_model="numpy")
def interpolate_height(
    x: float,
    y: float,
    heights: NDArray[numpy.float64],
    lower_x: float,
    lower_y: float,
    spacing: float,
) -> float:
    cell_x = min(max((x - lower_x) / spacing, 0.0), heights.shape[0] - 1.0)
    cell_y = min(max((y - lower_y) / spacing, 0.0), heights.shape[1] - 1.0)
    index_x = min(int(cell_x), heights.shape[0] - 2)
    index_y = min(int(cell_y), heights.shape[1] - 2)
    weight_x, weight_y = cell_x - index_x, cell_y - index_y
    near_height = (1.0 - weight_x) * heights[index_x, index_y] + weight_x * heights[index_x + 1, index_y]
    far_height = (1.0 - weight_x) * heights[index_x, index_y + 1] + weight_x * heights[index_x + 1, index_y + 1]
    return (1.0 - weight_y) * near_height + weight_y * far_height


##
## === SHAPE AND COLOUR
##


@numba.njit(error_model="numpy")
def _compute_land_distance(
    x: float,
    y: float,
    z: float,
    heights: NDArray[numpy.float64],
    lower_x: float,
    lower_y: float,
    spacing: float,
    half_width_x: float,
    half_width_y: float,
    depth: float,
    height_factor: float,
) -> float:
    """A block of land with flat sides, where water fills everything below height 0."""
    surface_height = max(interpolate_height(x, y, heights, lower_x, lower_y, spacing), 0.0)
    return max(
        height_factor * (z - surface_height),
        abs(x) - half_width_x,
        abs(y) - half_width_y,
        -depth - z,
    )


@numba.njit(error_model="numpy")
def _compute_land_color(
    x: float,
    y: float,
    z: float,
    heights: NDArray[numpy.float64],
    lower_x: float,
    lower_y: float,
    spacing: float,
    half_width_x: float,
    half_width_y: float,
    hill_height: float,
) -> Vector:
    height = interpolate_height(x, y, heights, lower_x, lower_y, spacing)
    is_side = max(abs(x) - half_width_x, abs(y) - half_width_y) > -0.5 * spacing
    if is_side or z < min(height, 0.0) - spacing:
        return EARTH_COLOR
    if height <= 0.0:
        return vector_operators.blend_vectors(SHALLOW_WATER_COLOR, DEEP_WATER_COLOR, min(-5.0 * height / hill_height, 1.0))
    if height < 0.02 * hill_height:
        return SAND_COLOR
    slope_x = interpolate_height(x + 4.0 * spacing, y, heights, lower_x, lower_y, spacing) - height
    slope_y = interpolate_height(x, y + 4.0 * spacing, heights, lower_x, lower_y, spacing) - height
    slope = numpy.sqrt(slope_x**2 + slope_y**2) / (4.0 * spacing)
    rock_weight = min(max((slope - GRASS_MAX_SLOPE) / (ROCK_MIN_SLOPE - GRASS_MAX_SLOPE), 0.0), 1.0)
    grass_color = vector_operators.blend_vectors(GRASS_COLOR, HILLTOP_COLOR, min(height / hill_height, 1.0))
    return vector_operators.blend_vectors(grass_color, ROCK_COLOR, rock_weight)


def _compute_height_factor(
    *,
    heights: FloatArray,
    spacing: float,
) -> float:
    """
    Compute what turns the height above the ground into a distance that is never too large.

    Straight down is not the shortest way to a slope. The steepest one decides, so that no ray can jump through a hill.
    """
    steepest_x = float(numpy.max(numpy.abs(numpy.diff(heights, axis=0)))) / spacing
    steepest_y = float(numpy.max(numpy.abs(numpy.diff(heights, axis=1)))) / spacing
    return 1.0 / math.sqrt(1.0 + steepest_x**2 + steepest_y**2)


##
## === LANDSCAPE TO SURFACE
##


def make_land(
    landscape: Landscape,
    *,
    box: Box,
    passed_distance: float = 0.0,
) -> Surface:
    """
    Make the block of land that fits below `box`, with the water at height 0.

    The hills go on forever along x, and the block shows a piece of them. With a larger `passed_distance`, in m, they have moved that much further towards -x.
    """
    lower_x, lower_y, _ = box.lower_corner
    upper_x, upper_y, _ = box.upper_corner
    half_width_x, half_width_y = 0.5 * (upper_x - lower_x), 0.5 * (upper_y - lower_y)
    if not (math.isclose(lower_x, -half_width_x) and math.isclose(lower_y, -half_width_y)):
        raise ValueError(f"`box` must be centred on x = 0 and y = 0; got a lower corner of {box.lower_corner}.")
    narrowest_width = 2.0 * min(half_width_x, half_width_y)
    spacing = narrowest_width / NUM_SAMPLES_ACROSS
    ## work out the heights at the same places on the land however far it has moved, or else its details would shimmer
    first_sample = math.floor((lower_x + passed_distance) / spacing)
    num_samples_x = math.ceil((upper_x - lower_x) / spacing) + 2
    first_x = first_sample * spacing - passed_distance
    heights = _compute_heights(
        spacing * numpy.arange(first_sample, first_sample + num_samples_x, dtype=numpy.float64),
        numpy.arange(lower_y, upper_y + spacing, spacing),
        landscape.hill_width,
        landscape.hill_height,
        landscape.seed,
    )
    depth = BLOCK_DEPTH_FRACTION * narrowest_width
    block_params = (heights, first_x, lower_y, spacing, half_width_x, half_width_y)
    height_factor = _compute_height_factor(
        heights=heights,
        spacing=spacing,
    )
    largest_height = max(float(numpy.max(heights)), depth)
    return Surface(
        signed_distance_fn=_compute_land_distance,
        signed_distance_params=(*block_params, depth, height_factor),
        color_fn=_compute_land_color,
        color_params=(*block_params, landscape.hill_height),
        bounds=Ball(
            center=(0.0, 0.0, 0.0),
            radius=1.01 * math.hypot(half_width_x, half_width_y, largest_height),
        ),
    )


## } MODULE
