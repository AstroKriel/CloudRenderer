## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Bubble:
    """
    A ball of air that is warmer and moister than its surroundings, with a smooth edge.

    Fields
    ---
    - `center_height_m`, `radius_m`:
        In m, with the height measured from the ground.

    - `excess_potential_temperature_k`, `excess_water_kg_per_kg`:
        How much warmer and moister the centre is, in K and in kg per kg of air.

    - `perturbation_fraction`:
        The size of random changes from cell to cell, as a fraction of the extra warmth and moisture. Without any, the bubble stays perfectly regular as it rises, which no real cloud is.
    """

    center_height_m: float
    radius_m: float
    excess_potential_temperature_k: float
    excess_water_kg_per_kg: float
    perturbation_fraction: float = 0.0

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "center_height_m",
                "excess_potential_temperature_k",
                "excess_water_kg_per_kg",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
            )
        validate_types.ensure_finite_scalar(
            param=self.radius_m,
            param_name="radius_m",
            require_positive=True,
            allow_zero=False,
        )
        validate_types.ensure_finite_scalar(
            param=self.perturbation_fraction,
            param_name="perturbation_fraction",
            require_positive=True,
            allow_zero=True,
        )


##
## === WARM BUBBLE
##


def generate_bubble_in_still_air(
    bubble: Bubble,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> FlowFields:
    """Put a bubble in the middle of still air; with one cell in y, it is a cylinder seen end on."""
    num_cells = atmosphere.domain.num_cells
    num_cells_x, num_cells_y, _ = num_cells
    cell_width_x_m, cell_width_y_m, _ = atmosphere.domain.cell_widths_m
    offsets_x = (numpy.arange(num_cells_x) + 0.5 - 0.5 * num_cells_x) * cell_width_x_m
    offsets_y = (numpy.arange(num_cells_y) + 0.5 - 0.5 * num_cells_y) * cell_width_y_m
    offsets_z = atmosphere.heights_m - bubble.center_height_m
    distances: FloatArray = numpy.sqrt(
        offsets_x[:, numpy.newaxis, numpy.newaxis]**2 + offsets_y[numpy.newaxis, :, numpy.newaxis]**2 +
        offsets_z[numpy.newaxis, numpy.newaxis, :]**2,
    )
    ## 1 at the centre, falling smoothly to 0 at the edge
    weights = numpy.cos(0.5 * numpy.pi * numpy.minimum(distances / bubble.radius_m, 1.0))**2
    if bubble.perturbation_fraction > 0.0:
        random_generator = numpy.random.default_rng(seed)
        weights *= 1.0 + bubble.perturbation_fraction * random_generator.normal(size=num_cells)
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=numpy.zeros(num_cells),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_potential_temperature_k=atmosphere.potential_temperature_k +
        bubble.excess_potential_temperature_k * weights,
        total_water_kg_per_kg=atmosphere.total_water_kg_per_kg + bubble.excess_water_kg_per_kg * weights,
        sim_time_s=0.0,
    )


## } MODULE
