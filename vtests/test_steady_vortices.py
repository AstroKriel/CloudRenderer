## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## local
from cloud_renderer import generate_atmospheres, move_air
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === STILL ATMOSPHERE
##

## dry, with the same potential temperature everywhere, so buoyancy is zero
NEUTRAL: generate_atmospheres.Sounding = generate_atmospheres.Sounding(
    heights_m=(0.0, 10_000.0),
    potential_temperature_k=(300.0, 300.0),
    total_water_kg_per_kg=(0.0, 0.0),
)

##
## === VORTEX TEST
##


class TestSteadyVortices:
    """
    A row of vortices that turn against each other between the ground and the top.

    The pressure holds them in place for ever, as in Taylor & Green (1937), Proc. R. Soc. Lond. A 158, 499, so any change is an error.
    """

    def __init__(
        self,
    ) -> None:
        self.box_width: float = 1000.0
        self.max_speed: float = 10.0
        self.end_time_s: float = 50.0
        self.cell_counts: list[int] = [16, 32, 64, 128]
        self.min_order: float = 1.8

    def _generate_flow_fields(
        self,
        atmosphere: Atmosphere,
    ) -> FlowFields:
        num_cells = len(atmosphere.heights_m)
        wavenumber = 2.0 * numpy.pi / self.box_width
        face_positions = numpy.arange(num_cells + 1) * atmosphere.domain.cell_widths_m[0]
        ## the flow comes from a stream function, so its divergence is exactly zero on the grid
        x_corners, z_corners = numpy.meshgrid(
            face_positions,
            face_positions,
            indexing="ij",
        )
        stream_values = self.max_speed / wavenumber * numpy.sin(
            wavenumber * x_corners,
        ) * numpy.sin(wavenumber * z_corners)
        x_faces = numpy.diff(stream_values, axis=1)[:-1] / atmosphere.domain.cell_widths_m[0]
        z_faces = -numpy.diff(stream_values, axis=0) / atmosphere.domain.cell_widths_m[0]
        shape = (num_cells, 1, num_cells)
        return FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=x_faces[:, numpy.newaxis, :],
                y_faces=numpy.zeros(shape),
                z_faces=z_faces[:, numpy.newaxis, :],
            ),
            liquid_potential_temperature_k=numpy.full(shape, 300.0),
            total_water_kg_per_kg=numpy.zeros(shape),
            sim_time_s=0.0,
        )

    def _compute_error(
        self,
        num_cells: int,
    ) -> float:
        atmosphere = generate_atmospheres.generate_atmosphere(
            NEUTRAL,
            domain=Domain(
                extents_m=(self.box_width, self.box_width / num_cells, self.box_width),
                num_cells=(num_cells, 1, num_cells),
            ),
        )
        ## the exact answer is for air that is equally dense everywhere
        atmosphere = dataclasses.replace(
            atmosphere,
            densities_kg_per_m3=numpy.ones(num_cells),
        )
        initial_flow_fields = self._generate_flow_fields(atmosphere)
        final_flow_fields = move_air.advance_until(
            initial_flow_fields,
            atmosphere=atmosphere,
            end_time_s=self.end_time_s,
        )
        velocity_change = final_flow_fields.velocity_m_per_s.x_faces - initial_flow_fields.velocity_m_per_s.x_faces
        return float(numpy.mean(numpy.abs(velocity_change))) / self.max_speed

    def _save_figure(
        self,
        errors: list[float],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "steady_vortices.png"
        figure_path.parent.mkdir(exist_ok=True)
        figure, panel = mpl_plot.subplots()
        panel.loglog(self.cell_counts, errors, "o-", label="measured")
        reference_errors = [errors[0] * (self.cell_counts[0] / _count)**2 for _count in self.cell_counts]
        panel.loglog(self.cell_counts, reference_errors, "k--", label="second order")
        panel.set_xlabel("number of cells along each axis")
        panel.set_ylabel("average change in velocity / fastest velocity")
        panel.legend()
        figure.savefig(figure_path, dpi=200)
        mpl_plot.close(figure)

    def run(
        self,
    ) -> None:
        errors = [self._compute_error(_num_cells) for _num_cells in self.cell_counts]
        self._save_figure(errors)
        measured_order = float(numpy.log2(errors[-2] / errors[-1]))
        assert measured_order > self.min_order, (
            f"expected an order of at least {self.min_order}; got {measured_order:.3f} from errors of {errors}."
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestSteadyVortices().run()

## } V-TEST
