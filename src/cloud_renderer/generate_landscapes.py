## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import functools
import math

from dataclasses import dataclass
from typing import NamedTuple

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_types
from hlidskjalf import vector_operators
from hlidskjalf.scene_types import (
    Ball,
    Box,
    FloatArray,
)
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.vector_operators import Vector

##
## === GLOBAL PARAMS
##

NUM_OCTAVES: int = 6
## raises the landscape by this fraction of `hill_height_m`, so that lakes cover less than half of it
LIFT_FRACTION: float = 0.15
## each octave has details about half as wide as the one before, and less than half as high
OCTAVE_FREQUENCY: float = 2.03
OCTAVE_HEIGHT: float = 0.45
## how many heights are worked out across the narrowest side of the landscape
NUM_SAMPLES_ACROSS: int = 640
## heights are worked out for this many steps along x at a time, and then kept, because most of them stay in view
NUM_STRIP_SAMPLES: int = 64
## enough for the strips of a few views at once; each takes about 0.7 MB
MAX_KEPT_STRIPS: int = 128
## how far down the block of ground goes, as a fraction of its narrowest side
BLOCK_DEPTH_FRACTION: float = 0.08

GRASS_COLOR: Vector = (0.10, 0.20, 0.05)
HILLTOP_COLOR: Vector = (0.22, 0.22, 0.09)
BROADLEAF_COLOR: Vector = (0.035, 0.11, 0.02)
CONIFER_COLOR: Vector = (0.012, 0.045, 0.03)
ROCK_COLOR: Vector = (0.27, 0.24, 0.20)
SAND_COLOR: Vector = (0.42, 0.36, 0.22)
SHALLOW_WATER_COLOR: Vector = (0.05, 0.20, 0.25)
DEEP_WATER_COLOR: Vector = (0.01, 0.06, 0.16)
EARTH_COLOR: Vector = (0.30, 0.21, 0.14)
## ground turns from grass to rock between these slopes
GRASS_MAX_SLOPE: float = 0.28
ROCK_MIN_SLOPE: float = 0.43
## slopes are measured over this distance, so that a boulder does not count as a hillside
SLOPE_DISTANCE_M: float = 40.0
## needleleaf trees take over from broadleaf ones above this fraction of `hill_height_m`
CONIFER_MIN_HEIGHT: float = 0.35
NUM_FOREST_OCTAVES: int = 4
## forests and hills need patterns of their own, so their seeds are this far apart
FOREST_SEED_SHIFT: int = 1000

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Landscape:
    """
    Hills, lakes, and forests, made from random numbers. The air does not feel the hills, but `heat_ground` lets each type of ground warm and moisten it differently.

    Fields
    ---
    - `hill_width_m`:
        The typical distance from one hill to the next, in m.

    - `hill_height_m`:
        About how high the highest hills are above the water, in m. Keep it well below the clouds, which start at about 700 m.

    - `forest_width_m`:
        The typical distance from one patch of forest to the next, in m.

    - `forest_fraction`:
        How much of the landscape would be forest without lakes and rock, from 0 to 1; the rest is grass. High up, the trees are needleleaf, and lower down broadleaf.

    - `seed`:
        The same seed always gives the same landscape.
    """

    hill_width_m: float = 2600.0
    hill_height_m: float = 300.0
    forest_width_m: float = 1800.0
    forest_fraction: float = 0.45
    seed: int = 0

    def __post_init__(
        self,
    ) -> None:
        for param_name, param in (
            ("hill_width_m", self.hill_width_m),
            ("hill_height_m", self.hill_height_m),
            ("forest_width_m", self.forest_width_m),
        ):
            validate_types.ensure_finite_scalar(
                param=param,
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )
        validate_types.ensure_in_bounds(
            param=self.forest_fraction,
            param_name="forest_fraction",
            min_value=0.0,
            max_value=1.0,
        )
        validate_types.ensure_finite_int(
            param=self.seed,
            param_name="seed",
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


@numba.njit(error_model="numpy")
def _sum_octaves(
    x: float,
    y: float,
    width_m: float,
    num_octaves: int,
    seed: int,
) -> float:
    """Add up noise at ever smaller scales, around 0; the widest has details of about `width_m`."""
    summed_noise = 0.0
    octave_height = 1.0
    frequency = 1.0 / width_m
    for octave_index in range(num_octaves):
        summed_noise += octave_height * (
            _compute_noise(frequency * x, frequency * y, seed + octave_index) - 0.5
        )
        octave_height *= OCTAVE_HEIGHT
        frequency *= OCTAVE_FREQUENCY
    return summed_noise


@numba.njit(error_model="numpy")
def compute_height(
    x: float,
    y: float,
    hill_width_m: float,
    hill_height_m: float,
    seed: int,
) -> float:
    """Compute the height of the landscape; water is at height 0, and what is below it is the bottom of a lake."""
    return hill_height_m * (LIFT_FRACTION + 2.0 * _sum_octaves(x, y, hill_width_m, NUM_OCTAVES, seed))


@numba.njit(error_model="numpy")
def compute_forest_value(
    x: float,
    y: float,
    forest_width_m: float,
    seed: int,
) -> float:
    """Compute a number that is above `find_forest_edge` where there are trees, if the ground allows them."""
    return _sum_octaves(x, y, forest_width_m, NUM_FOREST_OCTAVES, seed + FOREST_SEED_SHIFT)


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _sample_landscape(
    x_values: NDArray[numpy.float64],
    y_values: NDArray[numpy.float64],
    hill_width_m: float,
    hill_height_m: float,
    forest_width_m: float,
    seed: int,
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64]]:
    heights_m = numpy.empty((x_values.shape[0], y_values.shape[0]))
    forest_values = numpy.empty_like(heights_m)
    for index_x in numba.prange(x_values.shape[0]):
        for index_y in range(y_values.shape[0]):
            x, y = x_values[index_x], y_values[index_y]
            heights_m[index_x, index_y] = compute_height(x, y, hill_width_m, hill_height_m, seed)
            forest_values[index_x, index_y] = compute_forest_value(x, y, forest_width_m, seed)
    return heights_m, forest_values


@functools.lru_cache(maxsize=MAX_KEPT_STRIPS)
def _sample_strip(
    landscape: Landscape,
    *,
    strip_index: int,
    lower_y_m: float,
    upper_y_m: float,
    spacing_m: float,
) -> tuple[FloatArray, FloatArray]:
    """Work out the heights and forest values of one strip across the landscape; strip 0 starts at x = 0, before the landscape has moved."""
    first_sample = strip_index * NUM_STRIP_SAMPLES
    heights_m, forest_values = _sample_landscape(
        spacing_m * numpy.arange(first_sample, first_sample + NUM_STRIP_SAMPLES, dtype=numpy.float64),
        numpy.arange(lower_y_m, upper_y_m + spacing_m, spacing_m),
        landscape.hill_width_m,
        landscape.hill_height_m,
        landscape.forest_width_m,
        landscape.seed,
    )
    ## later pictures read the same arrays
    heights_m.flags.writeable = False
    forest_values.flags.writeable = False
    return heights_m, forest_values


def _join_strips(
    landscape: Landscape,
    *,
    first_sample: int,
    num_samples_x: int,
    lower_y_m: float,
    upper_y_m: float,
    spacing_m: float,
) -> tuple[FloatArray, FloatArray]:
    """Get the heights and forest values of `num_samples_x` steps along x; only strips that are new in view are worked out."""
    first_strip_index = first_sample // NUM_STRIP_SAMPLES
    last_strip_index = (first_sample + num_samples_x - 1) // NUM_STRIP_SAMPLES
    strips = [
        _sample_strip(
            landscape,
            strip_index=_strip_index,
            lower_y_m=lower_y_m,
            upper_y_m=upper_y_m,
            spacing_m=spacing_m,
        ) for _strip_index in range(first_strip_index, last_strip_index + 1)
    ]
    heights_m, forest_values = (numpy.concatenate(_strip_grids) for _strip_grids in zip(*strips, strict=True))
    start_index = first_sample - first_strip_index * NUM_STRIP_SAMPLES
    stop_index = start_index + num_samples_x
    return heights_m[start_index:stop_index], forest_values[start_index:stop_index]


@functools.lru_cache(maxsize=16)
def find_forest_edge(
    landscape: Landscape,
) -> float:
    """Find the forest value that `forest_fraction` of a large landscape is above."""
    positions = numpy.random.default_rng(0).uniform(
        -200.0,
        200.0,
        size=(20_000, 2),
    ) * landscape.forest_width_m
    forest_values = [
        compute_forest_value(_x, _y, landscape.forest_width_m, landscape.seed) for _x, _y in positions
    ]
    return float(numpy.quantile(forest_values, 1.0 - landscape.forest_fraction))


@numba.njit(error_model="numpy")
def interpolate_height(
    x: float,
    y: float,
    heights_m: NDArray[numpy.float64],
    lower_x_m: float,
    lower_y_m: float,
    spacing_m: float,
) -> float:
    cell_x = min(max((x - lower_x_m) / spacing_m, 0.0), heights_m.shape[0] - 1.0)
    cell_y = min(max((y - lower_y_m) / spacing_m, 0.0), heights_m.shape[1] - 1.0)
    index_x = min(int(cell_x), heights_m.shape[0] - 2)
    index_y = min(int(cell_y), heights_m.shape[1] - 2)
    weight_x, weight_y = cell_x - index_x, cell_y - index_y
    near_height = (1.0 - weight_x) * heights_m[index_x, index_y] + weight_x * heights_m[index_x + 1, index_y]
    far_height = (1.0 - weight_x) * heights_m[index_x, index_y + 1] + weight_x * heights_m[
        index_x + 1,
        index_y + 1,
    ]
    return (1.0 - weight_y) * near_height + weight_y * far_height


##
## === TYPES OF GROUND
##


class GroundFractions(NamedTuple):
    """How much of the ground at one point is of each type; they add up to 1."""

    water: float
    grass: float
    broadleaf: float
    conifer: float
    rock: float


@numba.njit(error_model="numpy")
def compute_ground_fractions(
    height: float,
    slope: float,
    forest_value: float,
    forest_edge: float,
    hill_height_m: float,
) -> GroundFractions:
    """Say what covers the ground: water below height 0, rock on steep slopes, and trees or grass on the rest."""
    rock = min(max((slope - GRASS_MAX_SLOPE) / (ROCK_MIN_SLOPE - GRASS_MAX_SLOPE), 0.0), 1.0)
    is_low = height < CONIFER_MIN_HEIGHT * hill_height_m
    if height <= 0.0:
        return GroundFractions(1.0, 0.0, 0.0, 0.0, 0.0)
    elif forest_value <= forest_edge:
        return GroundFractions(0.0, 1.0 - rock, 0.0, 0.0, rock)
    elif is_low:
        return GroundFractions(0.0, 0.0, 1.0 - rock, 0.0, rock)
    else:
        return GroundFractions(0.0, 0.0, 0.0, 1.0 - rock, rock)


##
## === SHAPE AND COLOUR
##


@numba.njit(error_model="numpy")
def _compute_landscape_distance(
    x: float,
    y: float,
    z: float,
    heights_m: NDArray[numpy.float64],
    lower_x_m: float,
    lower_y_m: float,
    spacing_m: float,
    half_width_x_m: float,
    half_width_y_m: float,
    depth: float,
    height_factor: float,
) -> float:
    """A block of ground with flat sides, where water fills everything below height 0."""
    surface_height = max(interpolate_height(x, y, heights_m, lower_x_m, lower_y_m, spacing_m), 0.0)
    return max(
        height_factor * (z - surface_height),
        abs(x) - half_width_x_m,
        abs(y) - half_width_y_m,
        -depth - z,
    )


@numba.njit(error_model="numpy")
def _compute_landscape_color(
    x: float,
    y: float,
    z: float,
    heights_m: NDArray[numpy.float64],
    lower_x_m: float,
    lower_y_m: float,
    spacing_m: float,
    half_width_x_m: float,
    half_width_y_m: float,
    forest_values: NDArray[numpy.float64],
    forest_edge: float,
    hill_height_m: float,
) -> Vector:
    height = interpolate_height(x, y, heights_m, lower_x_m, lower_y_m, spacing_m)
    is_side = max(abs(x) - half_width_x_m, abs(y) - half_width_y_m) > -0.5 * spacing_m
    is_underneath = z < min(height, 0.0) - spacing_m
    is_shore = height < 0.02 * hill_height_m
    if is_side or is_underneath:
        return EARTH_COLOR
    elif height <= 0.0:
        return vector_operators.blend_vectors(
            SHALLOW_WATER_COLOR,
            DEEP_WATER_COLOR,
            min(-5.0 * height / hill_height_m, 1.0),
        )
    elif is_shore:
        return SAND_COLOR
    else:
        slope_x = interpolate_height(
            x + SLOPE_DISTANCE_M,
            y,
            heights_m,
            lower_x_m,
            lower_y_m,
            spacing_m,
        ) - height
        slope_y = interpolate_height(
            x,
            y + SLOPE_DISTANCE_M,
            heights_m,
            lower_x_m,
            lower_y_m,
            spacing_m,
        ) - height
        ground_fractions = compute_ground_fractions(
            height,
            numpy.sqrt(slope_x**2 + slope_y**2) / SLOPE_DISTANCE_M,
            interpolate_height(x, y, forest_values, lower_x_m, lower_y_m, spacing_m),
            forest_edge,
            hill_height_m,
        )
        grass_color = vector_operators.blend_vectors(
            GRASS_COLOR,
            HILLTOP_COLOR,
            min(height / hill_height_m, 1.0),
        )
        ## no point has two types of plants
        if ground_fractions.broadleaf > 0.0:
            plant_color = BROADLEAF_COLOR
        elif ground_fractions.conifer > 0.0:
            plant_color = CONIFER_COLOR
        else:
            plant_color = grass_color
        return vector_operators.blend_vectors(plant_color, ROCK_COLOR, ground_fractions.rock)


def _compute_height_factor(
    *,
    heights_m: FloatArray,
    spacing_m: float,
) -> float:
    """
    Compute what turns the height above the ground into a distance that is never too large.

    Straight down is not the shortest way to a slope. The steepest one decides, so that no ray can jump through a hill.
    """
    steepest_x = float(numpy.max(numpy.abs(numpy.diff(heights_m, axis=0)))) / spacing_m
    steepest_y = float(numpy.max(numpy.abs(numpy.diff(heights_m, axis=1)))) / spacing_m
    return 1.0 / math.sqrt(1.0 + steepest_x**2 + steepest_y**2)


##
## === LANDSCAPE TO SURFACE
##


def generate_landscape_surface(
    landscape: Landscape,
    *,
    box: Box,
    passed_distance_m: float = 0.0,
) -> Surface:
    """
    Generate the landscape as a block of ground that fits below `box`, with the water at height 0.

    The hills go on forever along x, and the block shows a piece of them. With a larger `passed_distance_m`, in m, they have moved that much further towards -x.
    """
    lower_x_m, lower_y_m, _ = box.lower_corner
    upper_x_m, upper_y_m, _ = box.upper_corner
    half_width_x_m, half_width_y_m = 0.5 * (upper_x_m - lower_x_m), 0.5 * (upper_y_m - lower_y_m)
    is_centered_x = math.isclose(lower_x_m, -half_width_x_m)
    is_centered_y = math.isclose(lower_y_m, -half_width_y_m)
    if not (is_centered_x and is_centered_y):
        raise ValueError(
            f"`box` must be centred on x = 0 and y = 0; got a lower corner of {box.lower_corner}.",
        )
    narrowest_width = 2.0 * min(half_width_x_m, half_width_y_m)
    spacing_m = narrowest_width / NUM_SAMPLES_ACROSS
    ## work out the heights at the same places in the landscape however far it has moved, or else its details would shimmer
    first_sample = math.floor((lower_x_m + passed_distance_m) / spacing_m)
    num_samples_x = math.ceil((upper_x_m - lower_x_m) / spacing_m) + 2
    first_x = first_sample * spacing_m - passed_distance_m
    heights_m, forest_values = _join_strips(
        landscape,
        first_sample=first_sample,
        num_samples_x=num_samples_x,
        lower_y_m=lower_y_m,
        upper_y_m=upper_y_m,
        spacing_m=spacing_m,
    )
    depth = BLOCK_DEPTH_FRACTION * narrowest_width
    block_params = (heights_m, first_x, lower_y_m, spacing_m, half_width_x_m, half_width_y_m)
    height_factor = _compute_height_factor(
        heights_m=heights_m,
        spacing_m=spacing_m,
    )
    largest_height = max(float(numpy.max(heights_m)), depth)
    return Surface(
        signed_distance_fn=_compute_landscape_distance,
        signed_distance_params=(*block_params, depth, height_factor),
        color_fn=_compute_landscape_color,
        color_params=(
            *block_params,
            forest_values,
            find_forest_edge(landscape),
            landscape.hill_height_m,
        ),
        bounding_ball=Ball(
            center=(0.0, 0.0, 0.0),
            radius=1.01 * math.hypot(half_width_x_m, half_width_y_m, largest_height),
        ),
    )


## } MODULE
