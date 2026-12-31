## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import NamedTuple

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer.cloud_types import Lighting

##
## === GLOBAL PARAMS
##

## how quickly the sky darkens away from the horizon
SKY_FALLOFF: float = 3.5

##
## === DATA TYPES
##


class LightParams(NamedTuple):
    """The fields of `Lighting`, in a form that compiled loops can read; the rows of `colors` are named below."""

    light_x: float
    light_y: float
    light_z: float
    colors: FloatArray


##
## === LIGHT THAT RAYS READ
##

LIGHT_ROW: int = 0
ZENITH_ROW: int = 1
HORIZON_ROW: int = 2
GROUND_ROW: int = 3


def create_light_params(
    lighting: Lighting,
) -> LightParams:
    light_x, light_y, light_z = lighting.light_direction
    return LightParams(
        light_x=light_x,
        light_y=light_y,
        light_z=light_z,
        colors=numpy.array(
            [
                lighting.light_color,
                lighting.zenith_color,
                lighting.horizon_color,
                lighting.ground_color,
            ],
            dtype=numpy.float64,
        ),
    )


@numba.njit(error_model="numpy")
def compute_surrounding_color(
    direction: Vector,
    light_params: LightParams,
) -> Vector:
    """Compute the light that reaches a cloud from the sky or the ground in one direction, without the light source."""
    colors = light_params.colors
    if direction[2] < 0.0:
        return (colors[GROUND_ROW, 0], colors[GROUND_ROW, 1], colors[GROUND_ROW, 2])
    else:
        horizon_weight = numpy.exp(-SKY_FALLOFF * direction[2])
        return (
            colors[ZENITH_ROW, 0] + horizon_weight * (colors[HORIZON_ROW, 0] - colors[ZENITH_ROW, 0]),
            colors[ZENITH_ROW, 1] + horizon_weight * (colors[HORIZON_ROW, 1] - colors[ZENITH_ROW, 1]),
            colors[ZENITH_ROW, 2] + horizon_weight * (colors[HORIZON_ROW, 2] - colors[ZENITH_ROW, 2]),
        )


@numba.njit(error_model="numpy")
def compute_background_color(
    direction: Vector,
    light_params: LightParams,
) -> Vector:
    """
    Compute what is seen behind the clouds in one direction; the disc of the light source is left out.

    Haze hides the ground, so every direction below the horizon has the colour of the horizon.
    """
    return compute_surrounding_color(
        (direction[0], direction[1], max(direction[2], 0.0)),
        light_params,
    )


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def compute_background_colors(
    ray_directions: FloatArray,
    light_params: LightParams,
) -> FloatArray:
    """Compute what is seen behind the clouds along each ray; shape (num_rays, 3)."""
    num_rays = ray_directions.shape[0]
    colors = numpy.empty((num_rays, 3))
    for ray_index in numba.prange(num_rays):
        color = compute_background_color(
            (ray_directions[ray_index, 0], ray_directions[ray_index, 1], ray_directions[ray_index, 2]),
            light_params,
        )
        for channel_index in range(3):
            colors[ray_index, channel_index] = color[channel_index]
    return colors


@numba.njit(error_model="numpy")
def compute_average_sky_color(
    light_params: LightParams,
) -> Vector:
    """Average the colour of the sky over every direction above the horizon."""
    colors = light_params.colors
    ## equal steps in height on a sphere cover equal areas, so this is the average of the weights above over heights 0 to 1
    horizon_weight = (1.0 - numpy.exp(-SKY_FALLOFF)) / SKY_FALLOFF
    return (
        colors[ZENITH_ROW, 0] + horizon_weight * (colors[HORIZON_ROW, 0] - colors[ZENITH_ROW, 0]),
        colors[ZENITH_ROW, 1] + horizon_weight * (colors[HORIZON_ROW, 1] - colors[ZENITH_ROW, 1]),
        colors[ZENITH_ROW, 2] + horizon_weight * (colors[HORIZON_ROW, 2] - colors[ZENITH_ROW, 2]),
    )


##
## === LIGHT TO SCREEN COLOURS
##


def convert_to_colors(
    light: FloatArray,
) -> FloatArray:
    """
    Turn light of any brightness into colours between 0 and 1.

    A cloud is many times brighter than the sky behind it. The curve (a fit by Narkowicz to the ACES film standard) squeezes the bright end instead of cutting it off, and the last step undoes the brightness curve of a screen.
    """
    squeezed_light = light * (2.51 * light + 0.03) / (light * (2.43 * light + 0.59) + 0.14)
    return numpy.clip(squeezed_light, 0.0, 1.0)**(1.0 / 2.2)


## } MODULE
