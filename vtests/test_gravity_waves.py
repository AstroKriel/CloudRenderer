## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## local
from cloud_renderer import make_atmospheres, move_air
from cloud_renderer.air_types import AirState, Velocity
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

    For a standing wave in a box, the frequency is `N * k_x / |k|`, where `N^2 = gravity * d(theta_k)/dz / theta_k` says how stable the air is.
    """

    def __init__(
        self,
    ) -> None:
        self.box_width: float = 1600.0
        self.num_cells_x: int = 64
        ## cells that are twice as tall as they are wide, cubes, and half as tall
        self.cell_counts_z: list[int] = [32, 64, 128]
        self.theta_gradient_k_per_m: float = 0.003  # K/m
        self.start_speed: float = 1e-3
        self.max_relative_error: float = 0.01

    def _measure_history(
        self,
        *,
        num_cells_z: int,
        frequency: float,
    ) -> tuple[list[float], list[float]]:
        """Follow the wave for one period; return the times, and the size of the wave in the vertical velocity."""
        box_width = self.box_width
        domain = Domain(
            extents_m=(box_width, box_width / self.num_cells_x, box_width),
            num_cells=(self.num_cells_x, 1, num_cells_z),
        )
        atmosphere = make_atmospheres.make_atmosphere(
            make_atmospheres.Sounding(
                heights_m=(0.0, box_width),
                theta_k=(300.0, 300.0 + self.theta_gradient_k_per_m * box_width),
                total_water_kg_per_kg=(0.0, 0.0),
            ),
            domain=domain,
        )
        x_corners, z_corners = numpy.meshgrid(
            numpy.linspace(0.0, box_width, self.num_cells_x + 1),
            numpy.linspace(0.0, box_width, num_cells_z + 1),
            indexing="ij",
        )
        stream_values = numpy.sin(2.0 * numpy.pi * x_corners / box_width) * numpy.sin(
            numpy.pi * z_corners / box_width,
        )
        x_faces = numpy.diff(stream_values, axis=1)[:-1, numpy.newaxis, :] / domain.cell_widths_m[2]
        z_faces = -numpy.diff(stream_values, axis=0)[:, numpy.newaxis, :] / domain.cell_widths_m[0]
        speed_scale = self.start_speed / float(numpy.max(numpy.abs(z_faces)))
        shape = domain.num_cells
        state = AirState(
            velocity_m_per_s=Velocity(
                x_faces=speed_scale * x_faces,
                y_faces=numpy.zeros(shape),
                z_faces=speed_scale * z_faces,
            ),
            liquid_theta_k=numpy.broadcast_to(atmosphere.theta_k, shape).copy(),
            total_water_kg_per_kg=numpy.zeros(shape),
            time_seconds=0.0,
        )
        times = [0.0]
        wave_sizes = [1.0]
        for end_time_seconds in numpy.linspace(0.0, 2.0 * numpy.pi / frequency, 61)[1:]:
            state = move_air.advance_until(
                state,
                atmosphere=atmosphere,
                end_time_seconds=float(end_time_seconds),
            )
            times.append(state.time_seconds)
            overlap = float(numpy.sum(state.velocity_m_per_s.z_faces * z_faces))
            wave_sizes.append(overlap / speed_scale / float(numpy.sum(z_faces**2)))
        return times, wave_sizes

    def _save_figure(
        self,
        *,
        histories: list[tuple[list[float], list[float]]],
        frequency: float,
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "gravity_waves.png"
        figure_path.parent.mkdir(exist_ok=True)
        fig, ax = mpl_plot.subplots()
        exact_times = numpy.array(histories[0][0])
        ax.plot(exact_times, numpy.cos(frequency * exact_times), "k-", label="exact")
        for marker, num_cells_z, (times, wave_sizes) in zip("ox+", self.cell_counts_z, histories,
                                                            strict=True):
            ax.plot(times, wave_sizes, marker, label=f"simulated, {num_cells_z} cells tall")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("vertical velocity / start")
        ax.legend()
        fig.savefig(figure_path, dpi=200)
        mpl_plot.close(fig)

    def run(
        self,
    ) -> None:
        ## the wave is one box wide and half a wave tall, so k_z is half of k_x
        mean_theta = 300.0 + 0.5 * self.theta_gradient_k_per_m * self.box_width
        stability = numpy.sqrt(make_atmospheres.GRAVITY_M_PER_S2 * self.theta_gradient_k_per_m / mean_theta)
        frequency = float(stability / numpy.sqrt(1.0 + 0.5**2))
        histories = [
            self._measure_history(
                num_cells_z=_num_cells_z,
                frequency=frequency,
            ) for _num_cells_z in self.cell_counts_z
        ]
        self._save_figure(
            histories=histories,
            frequency=frequency,
        )
        failed: list[str] = []
        for num_cells_z, (times, wave_sizes) in zip(self.cell_counts_z, histories, strict=True):
            measured_frequency = measure_frequency(
                times=times,
                wave_sizes=wave_sizes,
            )
            relative_error = abs(measured_frequency / frequency - 1.0)
            print(f"{num_cells_z} cells tall: relative error {relative_error:.1e}")
            if relative_error >= self.max_relative_error:
                failed.append(f"{num_cells_z} cells tall: {measured_frequency:.5f} 1/s")
        assert not failed, f"expected a frequency of {frequency:.5f} 1/s; got {failed}"


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestGravityWaves().run()

## } V-TEST
