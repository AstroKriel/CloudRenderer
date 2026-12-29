## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import condense_water, make_atmospheres
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.grid_types import AirArray
from cloud_renderer.make_atmospheres import Atmosphere

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Drive:
    """
    What keeps the air going: warmth and moisture from the ground, and a slow pull back to the weather it started with.

    Without the pull, the air would grow warmer and moister for as long as the ground feeds it. In nature, sinking air, heat lost to space, and fresh air from elsewhere prevent that. The pull stands in for all of them. It acts on the average of each layer, so it leaves the difference between a cloud and its surroundings alone.

    Fields
    ---
    - `ground_heating`, `ground_evaporation`:
        The power that goes into warming the lowest air, and into evaporating water into it, in W/m^2.

    - `recovery_time`:
        How long the pull takes to undo most of a change (all but 1/e of it), in s.

    - `mean_wind`:
        The average wind along x that the pull aims for in each layer of cells, in m/s.
    """

    ground_heating: float
    ground_evaporation: float
    recovery_time: float
    mean_wind: FloatArray

    def __post_init__(
        self,
    ) -> None:
        if not self.recovery_time > 0.0:
            raise ValueError(f"`recovery_time` must be positive; got {self.recovery_time}.")


##
## === APPLYING THE DRIVE
##


def _pull_layer_means(
    *,
    values: AirArray,
    target_means: FloatArray | float,
    fraction: float,
) -> AirArray:
    """Shift each layer as a whole, so that its mean moves by `fraction` of the way to the target."""
    ## add up with 64-bit numbers, because rounding errors pile up in the sum over a whole layer
    layer_means = numpy.mean(
        values,
        axis=(0, 1),
        dtype=numpy.float64,
    )
    shifts = numpy.asarray(
        fraction * (target_means - layer_means),
        dtype=values.dtype,
    )
    return values + shifts


def apply_drive(
    state: AirState,
    *,
    drive: Drive,
    atmosphere: Atmosphere,
    time_step: float,
) -> AirState:
    """Heat, moisten, and pull back the air for one step; `atmosphere` is the weather that it is pulled back to."""
    fraction = -float(numpy.expm1(-time_step / drive.recovery_time))
    liquid_theta = _pull_layer_means(
        values=state.liquid_theta,
        target_means=atmosphere.theta,
        fraction=fraction,
    )
    total_water = _pull_layer_means(
        values=state.total_water,
        target_means=atmosphere.total_water,
        fraction=fraction,
    )
    surface_temperature = atmosphere.theta[0] * atmosphere.exner[0]
    air_density = atmosphere.pressure[0] / (make_atmospheres.GAS_CONSTANT * surface_temperature)
    ## the lowest cells hold this much air above each square metre of ground, in kg/m^2
    layer_mass = air_density * atmosphere.domain.cell_widths[2]
    heat_per_theta = make_atmospheres.HEAT_CAPACITY * atmosphere.exner[0]
    liquid_theta[:, :, 0] += time_step * drive.ground_heating / (layer_mass * heat_per_theta)
    total_water[:, :, 0] += time_step * drive.ground_evaporation / (layer_mass * condense_water.LATENT_HEAT)
    ## shifting a layer sideways as a whole piles up no air, so the flow stays free of divergence
    return AirState(
        velocity=Velocity(
            x_faces=_pull_layer_means(
                values=state.velocity.x_faces,
                target_means=drive.mean_wind,
                fraction=fraction,
            ),
            y_faces=_pull_layer_means(
                values=state.velocity.y_faces,
                target_means=0.0,
                fraction=fraction,
            ),
            z_faces=state.velocity.z_faces,
        ),
        liquid_theta=liquid_theta,
        total_water=total_water,
        time=state.time,
    )


## } MODULE
