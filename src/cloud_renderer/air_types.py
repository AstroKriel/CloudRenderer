## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import combine_grids

##
## === VELOCITY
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

    x_faces: FloatArray
    y_faces: FloatArray
    z_faces: FloatArray

    def compute_divergence(
        self,
        cell_width: float,
    ) -> FloatArray:
        """Compute how much more air leaves each cell than enters it, per volume, in 1/s."""
        return combine_grids.compute_net_outflow(
            x_faces=self.x_faces,
            y_faces=self.y_faces,
            z_faces=self.z_faces,
            cell_width=cell_width,
        )

    @property
    def max_speed(
        self,
    ) -> float:
        return float(
            max(
                numpy.max(numpy.abs(self.x_faces)),
                numpy.max(numpy.abs(self.y_faces)),
                numpy.max(numpy.abs(self.z_faces)),
            ),
        )


##
## === AIR
##


@dataclass(frozen=True)
class AirState:
    """
    The air at one time, on a grid of cubic cells; a grid that is one cell deep in y is two-dimensional.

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
    liquid_theta: FloatArray
    total_water: FloatArray
    time: float


## } MODULE
