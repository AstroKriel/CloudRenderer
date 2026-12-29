## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import functools

## third-party
import numba
import numpy
import scipy.fft as scipy_fft

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer.air_types import Velocity
from cloud_renderer.grid_types import AirArray

##
## === PRESSURE
##


@functools.lru_cache(maxsize=4)
def _compute_wave_factors(
    *,
    num_cells: tuple[int, int, int],
    cell_widths_m: Vector,
) -> AirArray:
    """Compute what taking differences of differences multiplies each wave by; remembered, since every step needs it."""
    num_cells_x, num_cells_y, num_cells_z = num_cells
    ## the waves along x are those of a real field, so half of them say it all
    factors_x = (2.0 * numpy.cos(2.0 * numpy.pi * numpy.arange(num_cells_x // 2 + 1) / num_cells_x) -
                 2.0) / cell_widths_m[0]**2
    factors_y = (2.0 * numpy.cos(2.0 * numpy.pi * numpy.arange(num_cells_y) / num_cells_y) -
                 2.0) / cell_widths_m[1]**2
    factors_z = (2.0 * numpy.cos(numpy.pi * numpy.arange(num_cells_z) / num_cells_z) -
                 2.0) / cell_widths_m[2]**2
    wave_factors = (
        factors_x[:, numpy.newaxis, numpy.newaxis] + factors_y[numpy.newaxis, :, numpy.newaxis] +
        factors_z[numpy.newaxis, numpy.newaxis, :]
    )
    ## the mean has no differences; dividing by 1 leaves the mean that `_solve_poisson` chooses
    wave_factors[0, 0, 0] = 1.0
    wave_factors.setflags(write=False)
    return wave_factors


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,  # safe here, see `combine_grids.py`
)
def _push_air(
    x_faces: AirArray,
    y_faces: AirArray,
    z_faces: AirArray,
    potential: AirArray,
    cell_widths_m: Vector,
) -> tuple[AirArray, AirArray, AirArray]:
    """Subtract the slope of the potential from the flow through each face."""
    num_cells_x, num_cells_y, num_cells_z = potential.shape
    new_x_faces = numpy.empty_like(x_faces)
    new_y_faces = numpy.empty_like(y_faces)
    new_z_faces = numpy.empty_like(z_faces)
    typed_width_x = potential.dtype.type(cell_widths_m[0])
    typed_width_y = potential.dtype.type(cell_widths_m[1])
    typed_width_z = potential.dtype.type(cell_widths_m[2])
    for index_x in numba.prange(num_cells_x):
        left_x = index_x - 1
        for index_y in range(num_cells_y):
            left_y = index_y - 1
            ## nothing pushes air through the ground or the lid
            new_z_faces[index_x, index_y, 0] = z_faces[index_x, index_y, 0]
            new_z_faces[index_x, index_y, num_cells_z] = z_faces[index_x, index_y, num_cells_z]
            for index_z in range(num_cells_z):
                value = potential[index_x, index_y, index_z]
                new_x_faces[index_x, index_y, index_z] = (
                    x_faces[index_x, index_y, index_z] -
                    (value - potential[left_x, index_y, index_z]) / typed_width_x
                )
                new_y_faces[index_x, index_y, index_z] = (
                    y_faces[index_x, index_y, index_z] -
                    (value - potential[index_x, left_y, index_z]) / typed_width_y
                )
                if index_z > 0:
                    new_z_faces[index_x, index_y, index_z] = (
                        z_faces[index_x, index_y, index_z] -
                        (value - potential[index_x, index_y, index_z - 1]) / typed_width_z
                    )
    return new_x_faces, new_y_faces, new_z_faces


def _solve_poisson(
    *,
    source: AirArray,
    cell_widths_m: Vector,
) -> AirArray:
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
    ## only the differences of the pressure matter, so its mean is free to choose
    source_waves[0, 0, 0] = 0.0
    wave_factors = _compute_wave_factors(
        num_cells=(num_cells_x, num_cells_y, num_cells_z),
        cell_widths_m=cell_widths_m,
    )
    solution = numpy.asarray(
        scipy_fft.irfft2(
            source_waves / wave_factors.astype(source.dtype),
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
    velocity_m_per_s: Velocity,
    *,
    cell_widths_m: Vector,
) -> Velocity:
    """
    Push the air with whatever pressure makes as much of it leave each cell as enters.

    Sound crosses a cloud in seconds, while the cloud grows over minutes. So let sound be infinitely fast: the pressure then adjusts at once, and the time step need not follow it.
    """
    potential = _solve_poisson(
        source=velocity_m_per_s.compute_divergence(cell_widths_m),
        cell_widths_m=cell_widths_m,
    )
    x_faces, y_faces, z_faces = _push_air(
        x_faces=velocity_m_per_s.x_faces,
        y_faces=velocity_m_per_s.y_faces,
        z_faces=velocity_m_per_s.z_faces,
        potential=potential,
        cell_widths_m=cell_widths_m,
    )
    return Velocity(
        x_faces=x_faces,
        y_faces=y_faces,
        z_faces=z_faces,
    )


## } MODULE
