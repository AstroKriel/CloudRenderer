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

##
## === WAVE TEST
##


class TestGravityWaves:
    """
    Air that is nudged in a stable atmosphere bobs up and down, like a cork.

    For a standing wave in a box, the frequency is `N * k_x / |k|`, where `N^2 = gravity * d(theta)/dz / theta` says how stable the air is.
    """

    def __init__(
        self,
    ) -> None:
        self.num_cells: int = 64
        self.cell_width: float = 25.0
        self.theta_gradient: float = 0.003  # K/m
        self.start_speed: float = 1e-3
        self.max_relative_error: float = 0.01

    def _measure_history(
        self,
        *,
        frequency: float,
    ) -> tuple[list[float], list[float]]:
        """Follow the wave for one period; return the times, and the size of the wave in the vertical velocity."""
        box_width = self.num_cells * self.cell_width
        atmosphere = make_atmospheres.make_atmosphere(
            make_atmospheres.Sounding(
                heights=(0.0, box_width),
                theta=(300.0, 300.0 + self.theta_gradient * box_width),
                total_water=(0.0, 0.0),
            ),
            num_cells_z=self.num_cells,
            cell_width=self.cell_width,
        )
        face_positions = numpy.arange(self.num_cells + 1) * self.cell_width
        x_corners, z_corners = numpy.meshgrid(
            face_positions,
            face_positions,
            indexing="ij",
        )
        stream_values = numpy.sin(2.0 * numpy.pi * x_corners / box_width) * numpy.sin(
            numpy.pi * z_corners / box_width,
        )
        x_faces = numpy.diff(stream_values, axis=1)[:-1, numpy.newaxis, :]
        z_faces = -numpy.diff(stream_values, axis=0)[:, numpy.newaxis, :]
        speed_scale = self.start_speed / float(numpy.max(numpy.abs(z_faces)))
        shape = (self.num_cells, 1, self.num_cells)
        state = AirState(
            velocity=Velocity(
                x_faces=speed_scale * x_faces,
                y_faces=numpy.zeros(shape),
                z_faces=speed_scale * z_faces,
            ),
            liquid_theta=numpy.broadcast_to(atmosphere.theta, shape).copy(),
            total_water=numpy.zeros(shape),
            time=0.0,
        )
        times = [0.0]
        wave_sizes = [1.0]
        for end_time in numpy.linspace(0.0, 2.0 * numpy.pi / frequency, 61)[1:]:
            state = move_air.advance_until(
                state,
                atmosphere=atmosphere,
                end_time=float(end_time),
            )
            times.append(state.time)
            overlap = float(numpy.sum(state.velocity.z_faces * z_faces))
            wave_sizes.append(overlap / speed_scale / float(numpy.sum(z_faces**2)))
        return times, wave_sizes

    def _save_figure(
        self,
        *,
        times: list[float],
        wave_sizes: list[float],
        frequency: float,
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "gravity_waves.png"
        figure_path.parent.mkdir(exist_ok=True)
        fig, ax = mpl_plot.subplots()
        ax.plot(times, numpy.cos(frequency * numpy.array(times)), "k-", label="exact")
        ax.plot(times, wave_sizes, "o", label="simulated")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("vertical velocity / start")
        ax.legend()
        fig.savefig(figure_path, dpi=200)
        mpl_plot.close(fig)

    def run(
        self,
    ) -> None:
        ## the wave is one box wide and half a wave tall, so k_z is half of k_x
        mean_theta = 300.0 + 0.5 * self.theta_gradient * self.num_cells * self.cell_width
        stability = numpy.sqrt(make_atmospheres.GRAVITY * self.theta_gradient / mean_theta)
        frequency = float(stability / numpy.sqrt(1.0 + 0.5**2))
        times, wave_sizes = self._measure_history(frequency=frequency)
        self._save_figure(
            times=times,
            wave_sizes=wave_sizes,
            frequency=frequency,
        )
        ## the wave first passes through zero after a quarter of a period
        crossing_index = int(numpy.argmax(numpy.array(wave_sizes) < 0.0))
        size_before, size_after = wave_sizes[crossing_index - 1], wave_sizes[crossing_index]
        crossing_fraction = size_before / (size_before - size_after)
        time_before, time_after = times[crossing_index - 1], times[crossing_index]
        crossing_time = time_before + crossing_fraction * (time_after - time_before)
        measured_frequency = 0.5 * numpy.pi / crossing_time
        relative_error = abs(measured_frequency / frequency - 1.0)
        assert relative_error < self.max_relative_error, (
            f"expected a frequency of {frequency:.5f} 1/s; got {measured_frequency:.5f} 1/s."
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestGravityWaves().run()

## } V-TEST
