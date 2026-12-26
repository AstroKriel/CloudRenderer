## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy
import scipy.fft as scipy_fft
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer.air_types import Velocity

##
## === PRESSURE
##


def _solve_poisson(
    source: FloatArray,
    *,
    cell_width: float,
) -> FloatArray:
    """
    Find the field whose differences of differences equal `source`; its mean is zero.

    Waves turn this into a division, because the second difference of a wave is the same wave times a number. Cosines are used vertically, since they are flat at the ground and at the lid, where no air is pushed through.
    """
    num_cells_x, num_cells_y, num_cells_z = source.shape
    source_waves = numpy.asarray(
        scipy_fft.dct(
            source,
            axis=2,
            workers=-1,
        ),
    )
    source_waves = numpy.asarray(
        scipy_fft.rfft2(
            source_waves,
            axes=(1, 0),
            workers=-1,
        ),
    )
    factors_x = 2.0 * numpy.cos(2.0 * numpy.pi * numpy.arange(source_waves.shape[0]) / num_cells_x) - 2.0
    factors_y = 2.0 * numpy.cos(2.0 * numpy.pi * numpy.arange(num_cells_y) / num_cells_y) - 2.0
    factors_z = 2.0 * numpy.cos(numpy.pi * numpy.arange(num_cells_z) / num_cells_z) - 2.0
    wave_factors = (
        factors_x[:, numpy.newaxis, numpy.newaxis] + factors_y[numpy.newaxis, :, numpy.newaxis] +
        factors_z[numpy.newaxis, numpy.newaxis, :]
    ) / cell_width**2
    ## only the differences of the pressure matter, so its mean is free to choose
    wave_factors[0, 0, 0] = 1.0
    source_waves[0, 0, 0] = 0.0
    solution = numpy.asarray(
        scipy_fft.irfft2(
            source_waves / wave_factors,
            s=(num_cells_y, num_cells_x),
            axes=(1, 0),
            workers=-1,
        ),
    )
    return numpy.asarray(
        scipy_fft.idct(
            solution,
            axis=2,
            workers=-1,
        ),
    )


def remove_divergence(
    velocity: Velocity,
    *,
    cell_width: float,
) -> Velocity:
    """
    Push the air with whatever pressure makes as much of it leave each cell as enters.

    Sound crosses a cloud in seconds, while the cloud grows over minutes. So let sound be infinitely fast: the pressure then adjusts at once, and the time step need not follow it.
    """
    potential = _solve_poisson(
        velocity.compute_divergence(cell_width),
        cell_width=cell_width,
    )
    z_faces = velocity.z_faces.copy()
    z_faces[:, :, 1:-1] -= numpy.diff(potential, axis=2) / cell_width
    return Velocity(
        x_faces=velocity.x_faces - (potential - numpy.roll(potential, 1, axis=0)) / cell_width,
        y_faces=velocity.y_faces - (potential - numpy.roll(potential, 1, axis=1)) / cell_width,
        z_faces=z_faces,
    )


## } MODULE
