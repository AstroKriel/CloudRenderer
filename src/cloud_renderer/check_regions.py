## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Iterable

## third-party
import numpy

## local
from cloud_renderer import condense_water, prepare_air
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.domain_types import Distortion, Domain

##
## === GLOBAL PARAMS
##

## for the estimate of the tallest clouds: how much warmer than the mixed layer they start, and which part of them is
## replaced by the air around them per metre. Few clouds mix as little as this; the clouds of every type stayed below
## the estimate, or below `MIN_CLOUD_ROOM_M` above the mixed layer, in 3 hours
EXCESS_POTENTIAL_TEMPERATURE_K: float = 0.5
ENTRAINMENT_RATE_PER_M: float = 1.0e-4
PARCEL_STEP_M: float = 100.0
MIN_CLOUD_ROOM_M: float = 2000.0
## in a narrower region, the sides visibly hold clouds back: at 1600 m, `CUMULUS_MEDIOCRIS` only reach two thirds of
## their height
MIN_WIDTH_M: float = 3000.0

##
## === HEIGHT OF THE CLOUDS
##


def estimate_cloud_top(
    cloud_conditions: CloudConditions,
) -> float:
    """
    Estimate how high the very tallest clouds can rise, in m; most stop far below that.

    Follow one parcel of air from the mixed layer upwards, which slowly mixes with the air around it, and find where it is last lighter than its surroundings.
    """
    max_parcel_height_m = 1.5 * cloud_conditions.tropopause_height_m
    num_layers = math.ceil(max_parcel_height_m / PARCEL_STEP_M)
    atmosphere = prepare_air.generate_atmosphere(
        cloud_conditions,
        domain=Domain(
            extents_m=(PARCEL_STEP_M, PARCEL_STEP_M, num_layers * PARCEL_STEP_M),
            num_cells=(1, 1, num_layers),
        ),
    )
    entrained_fractions = numpy.where(
        atmosphere.heights_m > cloud_conditions.mixed_layer_depth_m,
        ENTRAINMENT_RATE_PER_M * PARCEL_STEP_M,
        0.0,
    )
    potential_temperature_k = numpy.empty(num_layers)
    total_water_kg_per_kg = numpy.empty(num_layers)
    layer_potential_temperature_k = (
        cloud_conditions.surface_potential_temperature_k + EXCESS_POTENTIAL_TEMPERATURE_K
    )
    layer_water_kg_per_kg = cloud_conditions.surface_water_kg_per_kg
    for index_z, entrained_fraction in enumerate(entrained_fractions):
        layer_potential_temperature_k += entrained_fraction * (
            atmosphere.potential_temperature_k[index_z] - layer_potential_temperature_k
        )
        layer_water_kg_per_kg += entrained_fraction * (
            atmosphere.total_water_kg_per_kg[index_z] - layer_water_kg_per_kg
        )
        potential_temperature_k[index_z] = layer_potential_temperature_k
        total_water_kg_per_kg[index_z] = layer_water_kg_per_kg
    parcel_potential_temperature_k = potential_temperature_k[numpy.newaxis, numpy.newaxis, :]
    parcel_water_kg_per_kg = total_water_kg_per_kg[numpy.newaxis, numpy.newaxis, :]
    buoyancy = condense_water.compute_buoyancy(
        liquid_potential_temperature_k=parcel_potential_temperature_k,
        total_water_kg_per_kg=parcel_water_kg_per_kg,
        cloud_water_kg_per_kg=condense_water.compute_cloud_water(
            liquid_potential_temperature_k=parcel_potential_temperature_k,
            total_water_kg_per_kg=parcel_water_kg_per_kg,
            atmosphere=atmosphere,
        ),
        atmosphere=atmosphere,
    )[0, 0]
    return float(numpy.max(atmosphere.heights_m[buoyancy > 0.0], initial=0.0))


##
## === CHECKS
##


def compute_min_region_width(
    domain: Domain,
) -> int:
    """Compute the smallest extent along x, in m, at which both sides of a domain of this shape are wide enough."""
    extent_x_m, extent_y_m, _ = domain.extents_m
    if domain.num_cells[1] == 1:
        return math.ceil(MIN_WIDTH_M)
    else:
        return math.ceil(MIN_WIDTH_M * max(extent_x_m / extent_y_m, 1.0))


def describe_distortions(
    cloud_conditions: CloudConditions,
    *,
    domain: Domain,
    width_fix: str,
    height_fix: str,
) -> list[Distortion]:
    """
    Say in which ways a region can be simulated but distorts the clouds; empty if there are none.

    A region that is one cell deep along y is two-dimensional on purpose, so its depth is left alone. `width_fix` and `height_fix` say how the user makes the region wider and taller, which depends on the command.
    """
    distortions: list[Distortion] = []
    is_flat = domain.num_cells[1] == 1
    if is_flat:
        width_m = domain.extents_m[0]
    else:
        width_m = min(domain.extents_m[:2])
    if width_m < MIN_WIDTH_M:
        distortions.append(
            Distortion(
                problem=f"domain too narrow: {width_m:.0f} m",
                effect="sides keep clouds from rising to their full height",
                fix=width_fix,
            ),
        )
    top_height_m = max(
        estimate_cloud_top(cloud_conditions),
        cloud_conditions.mixed_layer_depth_m + MIN_CLOUD_ROOM_M,
    )
    if domain.extents_m[2] < top_height_m:
        distortions.append(
            Distortion(
                problem=f"domain too short: {domain.extents_m[2]:.0f} m",
                effect=(
                    "clouds that reach the top flatten and spread sideways;"
                    f" they may rise to {top_height_m:.0f} m"
                ),
                fix=height_fix,
            ),
        )
    return distortions


def describe_all_distortions(
    all_conditions: Iterable[CloudConditions],
    *,
    domain: Domain,
    width_fix: str,
    height_fix: str,
) -> list[Distortion]:
    """Do the same for weather that changes between several conditions, without repeating a distortion."""
    distortions = [
        _distortion for _cloud_conditions in all_conditions for _distortion in describe_distortions(
            _cloud_conditions,
            domain=domain,
            width_fix=width_fix,
            height_fix=height_fix,
        )
    ]
    return list(dict.fromkeys(distortions))


## } MODULE
