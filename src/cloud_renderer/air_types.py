## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import combine_grids
from cloud_renderer.grid_types import AirArray

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Velocity:
    """
    How fast air moves through the faces of each cell, in m/s.

    Storing each component on the faces that it crosses makes it exact to ask whether as much air leaves a cell as enters it.

    Fields
    ---
    - `x_faces`, `y_faces`:
        Shape (num_cells_x, num_cells_y, num_cells_z); face `i` is on the lower side of cell `i`, and the sides are periodic.

    - `z_faces`:
        Shape (num_cells_x, num_cells_y, num_cells_z + 1); zero at the ground and at the lid.
    """

    x_faces: AirArray
    y_faces: AirArray
    z_faces: AirArray

    def compute_divergence(
        self,
        cell_widths: Vector,
    ) -> AirArray:
        """Compute how much more air leaves each cell than enters it, per volume, in 1/s."""
        return combine_grids.compute_net_outflow(
            x_faces=self.x_faces,
            y_faces=self.y_faces,
            z_faces=self.z_faces,
            cell_widths=cell_widths,
        )

    @property
    def max_speeds(
        self,
    ) -> Vector:
        """The fastest flow along x, y, and z."""
        return (
            float(numpy.max(numpy.abs(self.x_faces))),
            float(numpy.max(numpy.abs(self.y_faces))),
            float(numpy.max(numpy.abs(self.z_faces))),
        )


@dataclass(frozen=True)
class AirState:
    """
    The air at one time, on the cells of a `Domain`; a grid that is one cell deep in y is two-dimensional.

    All grids should hold the same type of number. The simulation then computes with that type, and the next state holds it too.

    Fields
    ---
    - `liquid_theta`:
        The temperature, in K, that the air would have if it were brought to a pressure of 1000 hPa and all its liquid were evaporated. Moving up or down and condensing water both leave it alone.

    - `total_water`:
        Vapour and liquid together, in kg per kg of air. Condensing leaves it alone too.

    - `time`:
        In seconds.
    """

    velocity: Velocity
    liquid_theta: AirArray
    total_water: AirArray
    time: float

    def convert_to(
        self,
        number_type: type[numpy.float32] | type[numpy.float64],
    ) -> "AirState":
        """Store every grid with 32-bit or 64-bit numbers; `time` stays as it is."""
        return AirState(
            velocity=Velocity(
                x_faces=self.velocity.x_faces.astype(number_type),
                y_faces=self.velocity.y_faces.astype(number_type),
                z_faces=self.velocity.z_faces.astype(number_type),
            ),
            liquid_theta=self.liquid_theta.astype(number_type),
            total_water=self.total_water.astype(number_type),
            time=self.time,
        )


## } MODULE
