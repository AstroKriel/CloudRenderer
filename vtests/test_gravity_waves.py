## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math

from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## local
from cloud_renderer import generate_atmospheres, move_air
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.domain_types import Domain

##
## === MEASUREMENT
##


def measure_frequency(
    *,
    times: list[float],
    wave_sizes: list[float],
) -> float:
    """The wave first passes through zero after a quarter of a period."""
    crossing_index = int(numpy.argmax(numpy.array(wave_sizes) < 0.0))
    size_before, size_after = wave_sizes[crossing_index - 1], wave_sizes[crossing_index]
    crossing_fraction = size_before / (size_before - size_after)
    time_before, time_after = times[crossing_index - 1], times[crossing_index]
    crossing_time = time_before + crossing_fraction * (time_after - time_before)
    return 0.5 * numpy.pi / crossing_time


##
## === WAVE TEST
##


class TestGravityWaves:
    """
    Air that is nudged in a stable atmosphere bobs up and down, like a cork.

    For a standing wave in a box, the frequency is `N * k_x / |k|`, where `N^2 = gravity * d(theta_k)/dz / theta_k` says how stable the air is. Where the density falls by a factor e over a height H, `|k|^2` gains a term `1 / (4 H^2)`, and the wave grows with height.
    """

    def __init__(
        self,
    ) -> None:
        self.box_width: float = 1600.0
        self.num_cells_x: int = 64
        ## cells that are twice as tall as they are wide, cubes, and half as tall
        self.cell_counts_z: list[int] = [32, 64, 128]
        self.potential_temperature_gradient_k_per_m: float = 0.003  # K/m
        ## real air thins out over about 8 km; a box this small only shows it if that goes much quicker
        self.density_heights_m: list[float] = [math.inf, 400.0]
        self.start_speed: float = 1e-3
        self.max_relative_error: float = 0.01

    def _measure_history(
        self,
        *,
        num_cells_z: int,
        density_height_m: float,
        frequency: float,
    ) -> tuple[list[float], list[float]]:
        """Follow the wave for one period; return the times, and the size of the wave in the vertical velocity."""
        box_width = self.box_width
        domain = Domain(
            extents_m=(box_width, box_width / self.num_cells_x, box_width),
            num_cells=(self.num_cells_x, 1, num_cells_z),
        )
        atmosphere = generate_atmospheres.generate_atmosphere(
            generate_atmospheres.Sounding(
                heights_m=(0.0, box_width),
                potential_temperature_k=(
                    300.0,
                    300.0 + self.potential_temperature_gradient_k_per_m * box_width,
                ),
                total_water_kg_per_kg=(0.0, 0.0),
            ),
            domain=domain,
        )
        atmosphere = dataclasses.replace(
            atmosphere,
            densities_kg_per_m3=numpy.exp(-atmosphere.heights_m / density_height_m),
        )
        x_corners, z_corners = numpy.meshgrid(
            numpy.linspace(0.0, box_width, self.num_cells_x + 1),
            numpy.linspace(0.0, box_width, num_cells_z + 1),
            indexing="ij",
        )
        stream_values = numpy.sin(2.0 * numpy.pi * x_corners / box_width) * numpy.sin(
            numpy.pi * z_corners / box_width,
        ) * numpy.exp(-0.5 * z_corners / density_height_m)
        ## this is a flow of mass, so divide by the density to get the speed
        density_profile = generate_atmospheres.compute_density_profile(atmosphere.densities_kg_per_m3)
        x_faces = numpy.diff(
            stream_values,
            axis=1,
        )[:-1, numpy.newaxis, :] / domain.cell_widths_m[2] / density_profile.cells_kg_per_m3
        z_faces = -numpy.diff(
            stream_values,
            axis=0,
        )[:, numpy.newaxis, :] / domain.cell_widths_m[0] / density_profile.faces_kg_per_m3
        speed_scale = self.start_speed / float(numpy.max(numpy.abs(z_faces)))
        shape = domain.num_cells
        flow_fields = FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=speed_scale * x_faces,
                y_faces=numpy.zeros(shape),
                z_faces=speed_scale * z_faces,
            ),
            liquid_potential_temperature_k=numpy.broadcast_to(
                atmosphere.potential_temperature_k,
                shape,
            ).copy(),
            total_water_kg_per_kg=numpy.zeros(shape),
            sim_time_s=0.0,
        )
        times = [0.0]
        wave_sizes = [1.0]
        for end_time_s in numpy.linspace(0.0, 2.0 * numpy.pi / frequency, 61)[1:]:
            flow_fields = move_air.advance_until(
                flow_fields,
                atmosphere=atmosphere,
                end_time_s=float(end_time_s),
            )
            times.append(flow_fields.sim_time_s)
            overlap = float(
                numpy.sum(density_profile.faces_kg_per_m3 * flow_fields.velocity_m_per_s.z_faces * z_faces),
            )
            wave_sizes.append(
                overlap / speed_scale / float(numpy.sum(density_profile.faces_kg_per_m3 * z_faces**2)),
            )
        return times, wave_sizes

    def _save_figure(
        self,
        *,
        histories: list[list[tuple[list[float], list[float]]]],
        frequencies: list[float],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "gravity_waves.png"
        figure_path.parent.mkdir(exist_ok=True)
        figure, panels = mpl_plot.subplots(
            nrows=2,
            sharex=True,
            figsize=(6.4, 8.0),
        )
        for panel, density_height_m, frequency, histories_of_height in zip(
                panels,
                self.density_heights_m,
                frequencies,
                histories,
                strict=True,
        ):
            exact_times = numpy.array(histories_of_height[0][0])
            panel.plot(exact_times, numpy.cos(frequency * exact_times), "k-", label="exact")
            for marker, num_cells_z, (times, wave_sizes) in zip(
                    "ox+",
                    self.cell_counts_z,
                    histories_of_height,
                    strict=True,
            ):
                panel.plot(times, wave_sizes, marker, label=f"simulated, {num_cells_z} cells tall")
            panel.set_title(f"density falls by a factor e over {density_height_m:.0f} m")
            panel.set_ylabel("vertical velocity / start")
        panels[0].legend()
        panels[1].set_xlabel("time (s)")
        figure.savefig(figure_path, dpi=200)
        mpl_plot.close(figure)

    def _compute_frequency(
        self,
        density_height_m: float,
    ) -> float:
        average_potential_temperature = (
            300.0 + 0.5 * self.potential_temperature_gradient_k_per_m * self.box_width
        )
        stability = math.sqrt(
            generate_atmospheres.GRAVITY_M_PER_S2 * self.potential_temperature_gradient_k_per_m /
            average_potential_temperature,
        )
        ## the wave is one box wide and half a wave tall
        wavenumber_x = 2.0 * math.pi / self.box_width
        wavenumber_z = math.pi / self.box_width
        wavenumber_squared = wavenumber_x**2 + wavenumber_z**2 + 0.25 / density_height_m**2
        return stability * wavenumber_x / math.sqrt(wavenumber_squared)

    def run(
        self,
    ) -> None:
        frequencies = [
            self._compute_frequency(_density_height_m) for _density_height_m in self.density_heights_m
        ]
        histories = [
            [
                self._measure_history(
                    num_cells_z=_num_cells_z,
                    density_height_m=_density_height_m,
                    frequency=_frequency,
                ) for _num_cells_z in self.cell_counts_z
            ] for _density_height_m, _frequency in zip(self.density_heights_m, frequencies, strict=True)
        ]
        self._save_figure(
            histories=histories,
            frequencies=frequencies,
        )
        failed: list[str] = []
        for density_height_m, frequency, histories_of_height in zip(
                self.density_heights_m,
                frequencies,
                histories,
                strict=True,
        ):
            for num_cells_z, (times, wave_sizes) in zip(self.cell_counts_z, histories_of_height, strict=True):
                measured_frequency = measure_frequency(
                    times=times,
                    wave_sizes=wave_sizes,
                )
                relative_error = abs(measured_frequency / frequency - 1.0)
                name = f"density height {density_height_m:.0f} m, {num_cells_z} cells tall"
                print(f"{name}: relative error {relative_error:.1e}")
                if relative_error >= self.max_relative_error:
                    failed.append(f"{name}: {measured_frequency:.5f} 1/s instead of {frequency:.5f} 1/s")
        assert not failed, f"wrong frequencies: {failed}"


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestGravityWaves().run()

## } V-TEST
