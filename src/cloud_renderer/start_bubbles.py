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
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.make_atmospheres import Atmosphere

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Bubble:
    """
    A ball of air that is warmer and moister than its surroundings, with a smooth edge.

    Fields
    ---
    - `center_height`, `radius`:
        In m, with the height measured from the ground.

    - `extra_theta`, `extra_water`:
        How much warmer and moister the centre is, in K and in kg per kg of air.

    - `unevenness`:
        The size of random changes from cell to cell, as a fraction of the extra warmth and moisture. Without any, the bubble stays perfectly regular as it rises, which no real cloud is.
    """

    center_height: float
    radius: float
    extra_theta: float
    extra_water: float
    unevenness: float = 0.0


##
## === WARM BUBBLE
##


def start_bubble(
    bubble: Bubble,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> AirState:
    """Put a bubble in the middle of still air; with one cell in y, it is a cylinder seen end on."""
    num_cells = atmosphere.domain.num_cells
    num_cells_x, num_cells_y, _ = num_cells
    cell_width_x, cell_width_y, _ = atmosphere.domain.cell_widths
    offsets_x = (numpy.arange(num_cells_x) + 0.5 - 0.5 * num_cells_x) * cell_width_x
    offsets_y = (numpy.arange(num_cells_y) + 0.5 - 0.5 * num_cells_y) * cell_width_y
    offsets_z = atmosphere.heights - bubble.center_height
    distances: FloatArray = numpy.sqrt(
        offsets_x[:, numpy.newaxis, numpy.newaxis]**2 + offsets_y[numpy.newaxis, :, numpy.newaxis]**2 +
        offsets_z[numpy.newaxis, numpy.newaxis, :]**2,
    )
    ## 1 at the centre, falling smoothly to 0 at the edge
    weights = numpy.cos(0.5 * numpy.pi * numpy.minimum(distances / bubble.radius, 1.0))**2
    if bubble.unevenness > 0.0:
        random_generator = numpy.random.default_rng(seed)
        weights *= 1.0 + bubble.unevenness * random_generator.normal(size=num_cells)
    return AirState(
        velocity=Velocity(
            x_faces=numpy.zeros(num_cells),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_theta=atmosphere.theta + bubble.extra_theta * weights,
        total_water=atmosphere.total_water + bubble.extra_water * weights,
        time=0.0,
    )


## } MODULE
