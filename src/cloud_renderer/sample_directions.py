## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## personal
from hlidskjalf.vector_operators import Vector

##
## === RANDOM TURNS
##


@numba.njit(error_model="numpy")
def _sample_cos_angle(
    asymmetry: float,
) -> float:
    """Pick the cosine of a random turn, so that each angle comes up as often as `compute_phase_function` says."""
    random_number = numpy.random.random()
    scattering_is_even = abs(asymmetry) < 1e-3
    if scattering_is_even:
        return 2.0 * random_number - 1.0
    else:
        ratio = (1.0 - asymmetry**2) / (1.0 - asymmetry + 2.0 * asymmetry * random_number)
        return (1.0 + asymmetry**2 - ratio**2) / (2.0 * asymmetry)


@numba.njit(error_model="numpy")
def sample_scattered_direction(
    direction: Vector,
    asymmetry: float,
) -> Vector:
    """Turn a direction by a random angle, towards a random side."""
    cos_angle = _sample_cos_angle(asymmetry)
    sin_angle = numpy.sqrt(
        max(
            1.0 - cos_angle**2,
            0.0,
        ),
    )
    azimuth_angle = 2.0 * numpy.pi * numpy.random.random()
    side_x = sin_angle * numpy.cos(azimuth_angle)
    side_y = sin_angle * numpy.sin(azimuth_angle)
    x, y, z = direction
    ## two unit vectors at right angles to the direction, and to each other, as in Duff et al. (2017), JCGT 6, 1
    z_sign = 1.0
    if z < 0.0:
        z_sign = -1.0
    scale_factor = -1.0 / (z_sign + z)
    cross_factor = x * y * scale_factor
    new_x = cos_angle * x + side_x * (1.0 + z_sign * x * x * scale_factor) + side_y * cross_factor
    new_y = cos_angle * y + side_x * z_sign * cross_factor + side_y * (z_sign + y * y * scale_factor)
    new_z = cos_angle * z - side_x * z_sign * x - side_y * y
    ## rounding errors would slowly change the length over hundreds of turns
    length = numpy.sqrt(new_x**2 + new_y**2 + new_z**2)
    return (new_x / length, new_y / length, new_z / length)


## } MODULE
