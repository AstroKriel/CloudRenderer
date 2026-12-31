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
from cloud_renderer.generate_atmospheres import DensityProfile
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
        Shape (num_cells_x, num_cells_y, num_cells_z + 1); zero at the ground and at the top.
    """

    x_faces: AirArray
    y_faces: AirArray
    z_faces: AirArray

    def compute_divergence(
        self,
        cell_widths_m: Vector,
        *,
        density_profile: DensityProfile,
    ) -> AirArray:
        """Compute which part of its air each cell loses, in 1/s; what leaves counts for more where air is denser."""
        return combine_grids.compute_net_outflow(
            x_faces=self.x_faces,
            y_faces=self.y_faces,
            z_faces=self.z_faces,
            cell_widths_m=cell_widths_m,
            density_profile=density_profile,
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
class FlowFields:
    """
    The fields that describe the air at one time, on the cells of a `Domain`; a grid that is one cell deep in y is two-dimensional.

    All grids should hold the same type of number. The simulation then computes with that type, and the next fields hold it too.

    Fields
    ---
    - `liquid_potential_temperature_k`:
        The temperature, in K, that the air would have if it were brought to a pressure of 1000 hPa and all its cloud were evaporated. Moving up or down and condensing water both leave it alone.

    - `total_water_kg_per_kg`:
        Vapour, droplets, and ice together, in kg per kg of air. Condensing leaves it alone too. Only falling ice changes both.

    - `sim_time_s`:
        In seconds.
    """

    velocity_m_per_s: Velocity
    liquid_potential_temperature_k: AirArray
    total_water_kg_per_kg: AirArray
    sim_time_s: float

    def convert_to(
        self,
        number_type: type[numpy.float32] | type[numpy.float64],
    ) -> "FlowFields":
        """Store every grid with 32-bit or 64-bit numbers; `sim_time_s` stays as it is."""
        return FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=self.velocity_m_per_s.x_faces.astype(number_type),
                y_faces=self.velocity_m_per_s.y_faces.astype(number_type),
                z_faces=self.velocity_m_per_s.z_faces.astype(number_type),
            ),
            liquid_potential_temperature_k=self.liquid_potential_temperature_k.astype(number_type),
            total_water_kg_per_kg=self.total_water_kg_per_kg.astype(number_type),
            sim_time_s=self.sim_time_s,
        )


## } MODULE
