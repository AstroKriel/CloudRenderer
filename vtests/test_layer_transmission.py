## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## personal
from hlidskjalf.scene_types import Box

## local
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === KNOWN ANSWER
##

## how far beyond the edge of a thick layer the light inside would fall to zero, in mean free paths (Milne problem)
EXTRAPOLATION_DEPTH: float = 0.7104
## Chandrasekhar's H function for straight-on light, with even scattering and no absorption
H_FUNCTION_STRAIGHT_ON: float = 2.9078


def compute_exact_transmission(
    optical_depth: float,
) -> float:
    """
    Compute the fraction of straight-on light that gets through a wide layer, by any number of scatterings.

    This holds for even scattering without absorption; the error falls as `exp(-optical_depth)`. The light falls as one over the thickness, not as its exponential, which is why a thick cloud is gray underneath instead of black.
    """
    escape_weight = numpy.sqrt(3.0) / 4.0 * H_FUNCTION_STRAIGHT_ON
    return float(4.0 / 3.0 * escape_weight / (optical_depth + 2.0 * EXTRAPOLATION_DEPTH))


##
## === LAYER TEST
##


class TestLayerTransmission:

    def __init__(
        self,
    ) -> None:
        self.optical_depths: list[float] = [4.0, 8.0, 16.0, 32.0]
        self.num_paths: int = 200_000
        self.max_sigmas: float = 4.0

    def _measure_transmission(
        self,
        optical_depth: float,
    ) -> tuple[float, float]:
        """Look up through a layer at a bright sky over black ground; return the brightness and its uncertainty."""
        ## wide enough that almost no path leaves through the sides
        half_width = 20.0 * optical_depth
        scene = TracedCloudScene(
            cloud=Cloud(
                extinctions_per_m=numpy.ones((4, 4, 4)),
                box=Box(
                    lower_corner=(-half_width, -half_width, 0.0),
                    upper_corner=(half_width, half_width, optical_depth),
                ),
            ),
            lighting=Lighting(
                light_color=(0.0, 0.0, 0.0),
                zenith_color=(1.0, 1.0, 1.0),
                horizon_color=(1.0, 1.0, 1.0),
                ground_color=(0.0, 0.0, 0.0),
            ),
            asymmetry=0.0,
            max_scatterings=100_000,
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([0.0, 0.0, -optical_depth]),
            ray_directions=numpy.tile([0.0, 0.0, 1.0], (self.num_paths, 1)),
        )
        transmission = float(numpy.mean(ray_colors[:, 0]))
        uncertainty = float(numpy.std(ray_colors[:, 0])) / self.num_paths**0.5
        return transmission, uncertainty

    def _save_figure(
        self,
        transmissions: list[float],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "layer_transmission.png"
        figure_path.parent.mkdir(exist_ok=True)
        figure, panel = mpl_plot.subplots()
        curve_depths = numpy.geomspace(2.0, 40.0, 100)
        panel.loglog(
            curve_depths,
            [compute_exact_transmission(_depth) for _depth in curve_depths],
            "k-",
            label="known answer",
        )
        panel.loglog(curve_depths, numpy.exp(-curve_depths), "k:", label="without scattering")
        panel.loglog(self.optical_depths, transmissions, "o", label="random paths")
        panel.set_ylim(1e-3, 1.0)
        panel.set_xlabel("optical depth of the layer")
        panel.set_ylabel("fraction of light that gets through")
        panel.legend()
        figure.savefig(figure_path, dpi=200)
        mpl_plot.close(figure)

    def run(
        self,
    ) -> None:
        transmissions: list[float] = []
        for optical_depth in self.optical_depths:
            transmission, uncertainty = self._measure_transmission(optical_depth)
            transmissions.append(transmission)
            exact_transmission = compute_exact_transmission(optical_depth)
            ## the known answer is itself only good to about this
            allowed_error = self.max_sigmas * uncertainty + 0.1 * numpy.exp(-optical_depth)
            assert abs(transmission - exact_transmission) < allowed_error, (
                f"expected {exact_transmission:.4f} through an optical depth of {optical_depth};"
                f" got {transmission:.4f} +/- {uncertainty:.4f}."
            )
        self._save_figure(transmissions)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestLayerTransmission().run()

## } V-TEST
