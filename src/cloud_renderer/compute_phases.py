## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

##
## === HENYEY-GREENSTEIN
##


@numba.njit(error_model="numpy")
def compute_phase(
    cos_angle: float,
    asymmetry: float,
) -> float:
    """
    Compute how much light turns through an angle, per steradian; over all directions it adds up to 1.

    `asymmetry` is the average cosine of the angle: 0 scatters evenly, and close to 1 mostly carries on forwards. Cloud droplets are much larger than the wavelength of light, so theirs is about 0.85. This formula (Henyey and Greenstein, 1941) copies that forward peak, but not the rainbow or the glory.
    """
    squared_distance = 1.0 + asymmetry**2 - 2.0 * asymmetry * cos_angle
    return (1.0 - asymmetry**2) / (4.0 * numpy.pi * squared_distance**1.5)


## } MODULE
