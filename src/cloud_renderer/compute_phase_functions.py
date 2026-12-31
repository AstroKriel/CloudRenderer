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
def compute_phase_function(
    cos_angle: float,
    asymmetry: float,
) -> float:
    """
    Compute how much light turns through an angle, per steradian; over all directions it adds up to 1.

    `asymmetry` is the average cosine of the angle: 0 scatters evenly, and close to 1 mostly carries on forwards. Cloud droplets are much larger than the wavelength of light, so theirs is about 0.85. This formula, from Henyey & Greenstein (1941), ApJ 93, 70, copies that forward peak, but not the rainbow or the glory.
    """
    squared_distance = 1.0 + asymmetry**2 - 2.0 * asymmetry * cos_angle
    return (1.0 - asymmetry**2) / (4.0 * numpy.pi * squared_distance**1.5)


@numba.njit(error_model="numpy")
def compute_diffuse_fraction(
    optical_depth: float,
    asymmetry: float,
) -> float:
    """
    Compute the fraction of light that gets through a layer of cloud when it may scatter any number of times.

    It falls far more slowly than the light that gets through untouched. Most scatterings barely turn the light, and nothing absorbs it, so it seeps through (the two-stream approximation).
    """
    return 1.0 / (1.0 + 0.75 * (1.0 - asymmetry) * optical_depth)


## } MODULE
