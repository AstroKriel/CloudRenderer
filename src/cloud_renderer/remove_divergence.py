## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba
import numpy
import scipy.fft as scipy_fft

from numpy.typing import NDArray

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer.air_types import Velocity
from cloud_renderer.generate_atmospheres import DensityProfile
from cloud_renderer.grid_types import AirArray

##
## === PRESSURE
##


@numba.njit(
    parallel=True,
    error_model="numpy",
    cache=True,  # safe here, see `combine_grids.py`
)
def _subtract_potential_gradient(
    x_faces: AirArray,
    y_faces: AirArray,
    z_faces: AirArray,
    potential: AirArray,
    cell_widths_m: Vector,
) -> tuple[AirArray, AirArray, AirArray]:
    """Subtract the gradient of the potential from the flow through each face."""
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
            ## nothing pushes air through the ground or the top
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


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _solve_columns(
    source_waves: NDArray[numpy.complexfloating[Any]],
    eigenvalues_x: NDArray[numpy.float64],
    eigenvalues_y: NDArray[numpy.float64],
    density_profile: DensityProfile,
    cell_width_z_m: float,
) -> NDArray[numpy.complexfloating[Any]]:
    """
    Solve for one column of numbers per horizontal wave.

    In each column, a layer only depends on the one below and the one above it. So use each layer to remove itself from the next one going up, and then fill in the answers going down (the Thomas algorithm).
    """
    num_waves_x, num_waves_y, num_cells_z = source_waves.shape
    solution_waves = numpy.empty_like(source_waves)
    ## 64-bit numbers here, because rounding errors would pile up along the column
    cell_densities = density_profile.cells_kg_per_m3.astype(numpy.float64)
    links = density_profile.faces_kg_per_m3.astype(numpy.float64) / cell_width_z_m**2
    ## nothing pushes air through the ground or the top
    links[0] = 0.0
    links[-1] = 0.0
    for index_x in numba.prange(num_waves_x):
        factors_above = numpy.empty(num_cells_z)
        partial_solution = numpy.empty(num_cells_z, dtype=numpy.complex128)
        for index_y in range(num_waves_y):
            eigenvalue = eigenvalues_x[index_x] + eigenvalues_y[index_y]
            is_zero_wavenumber = index_x == 0 and index_y == 0
            factor_above = 0.0
            value_below = 0.0j
            for index_z in range(num_cells_z):
                link_below, link_above = links[index_z], links[index_z + 1]
                pivot = eigenvalue * cell_densities[index_z
                                                    ] - link_below - link_above - link_below * factor_above
                source = cell_densities[index_z] * source_waves[index_x, index_y, index_z]
                if is_zero_wavenumber and index_z == num_cells_z - 1:
                    ## only the differences of the pressure matter, so one value is free to choose
                    pivot = 1.0
                    source = 0.0j
                    link_below = 0.0
                factor_above = link_above / pivot
                value_below = (source - link_below * value_below) / pivot
                factors_above[index_z] = factor_above
                partial_solution[index_z] = value_below
            value_above = 0.0j
            for index_z in range(num_cells_z - 1, -1, -1):
                value_above = partial_solution[index_z] - factors_above[index_z] * value_above
                solution_waves[index_x, index_y, index_z] = value_above
    return solution_waves


def _compute_laplacian_eigenvalues(
    *,
    num_waves: int,
    num_cells: int,
    cell_width_m: float,
) -> NDArray[numpy.float64]:
    """Compute what taking differences of differences along one side multiplies each wave by."""
    return (2.0 * numpy.cos(2.0 * numpy.pi * numpy.arange(num_waves) / num_cells) - 2.0) / cell_width_m**2


def _solve_poisson(
    *,
    source: AirArray,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> AirArray:
    """
    Find the potential whose gradient has the divergence `source`, up to a constant.

    Horizontally, waves turn this into a multiplication, because the second difference of a wave is the same wave times a number. Vertically, the density changes, which mixes waves, so the layers are solved one after the other.
    """
    num_cells_x, num_cells_y, _ = source.shape
    source_waves = numpy.asarray(
        scipy_fft.rfft2(
            source,
            axes=(1, 0),
            workers=-1,
        ),
    )
    ## the waves along x are those of a real field, so half of them say it all
    num_waves_x = num_cells_x // 2 + 1
    solution_waves = _solve_columns(
        source_waves,
        _compute_laplacian_eigenvalues(
            num_waves=num_waves_x,
            num_cells=num_cells_x,
            cell_width_m=cell_widths_m[0],
        ),
        _compute_laplacian_eigenvalues(
            num_waves=num_cells_y,
            num_cells=num_cells_y,
            cell_width_m=cell_widths_m[1],
        ),
        density_profile,
        cell_widths_m[2],
    )
    return numpy.asarray(
        scipy_fft.irfft2(
            solution_waves,
            s=(num_cells_y, num_cells_x),
            axes=(1, 0),
            workers=-1,
        ),
    )


def remove_divergence(
    velocity_m_per_s: Velocity,
    *,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> Velocity:
    """
    Push the air with whatever pressure makes as much of it leave each cell as enters.

    Sound crosses a cloud in seconds, while the cloud grows over minutes. So let sound be infinitely fast: the pressure then adjusts at once, and the time step need not follow it.
    """
    potential = _solve_poisson(
        source=velocity_m_per_s.compute_divergence(
            cell_widths_m,
            density_profile=density_profile,
        ),
        cell_widths_m=cell_widths_m,
        density_profile=density_profile,
    )
    x_faces, y_faces, z_faces = _subtract_potential_gradient(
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
