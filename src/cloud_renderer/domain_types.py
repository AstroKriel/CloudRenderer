## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass

## personal
from heimdall import validate_types
from hlidskjalf.vector_operators import Vector

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Distortion:
    """One way in which a domain distorts the clouds: what is wrong with it, what that does to them, and how the user fixes it."""

    problem: str
    effect: str
    fix: str


@dataclass(frozen=True)
class Domain:
    """
    The region that the air is simulated in: how far it reaches, and how finely it is divided, along x, y, and z.

    The two are separate choices, so the same number of cells can go over a large region, or be concentrated on a small one.

    Fields
    ---
    - `extents_m`:
        In m, from one side to the other, and from the ground to the top. Clouds are shaped by the sides once the region is narrower than about 3 km, and need a region that is taller than they can rise; see `check_regions.estimate_cloud_top`.

    - `num_cells`:
        One cell along y makes the air two-dimensional. The cells need not be cubes, but the shortest side sets the time step, so one that is much shorter than the others is wasteful.
    """

    extents_m: Vector
    num_cells: tuple[int, int, int]

    def __post_init__(
        self,
    ) -> None:
        for param_name in ("extents_m", "num_cells"):
            validate_types.ensure_tuple_of_numbers(
                param=getattr(self, param_name),
                param_name=param_name,
                seq_length=3,
            )
        for axis_index, extent in enumerate(self.extents_m):
            validate_types.ensure_finite_scalar(
                param=extent,
                param_name=f"extents_m[{axis_index}]",
                require_positive=True,
                allow_zero=False,
            )
        for axis_index, num_cells_along_axis in enumerate(self.num_cells):
            validate_types.ensure_finite_int(
                param=num_cells_along_axis,
                param_name=f"num_cells[{axis_index}]",
                require_positive=True,
                allow_zero=False,
            )

    @property
    def cell_widths_m(
        self,
    ) -> Vector:
        """The length of a cell along x, y, and z, in m."""
        return (
            self.extents_m[0] / self.num_cells[0],
            self.extents_m[1] / self.num_cells[1],
            self.extents_m[2] / self.num_cells[2],
        )


##
## === OTHER SIZES
##


def _count_cells(
    *,
    extent_m: float,
    cell_width_m: float,
) -> int:
    num_cells = max(round(extent_m / cell_width_m), 1)
    is_whole_number = math.isclose(num_cells * cell_width_m, extent_m, rel_tol=1e-6)
    if not is_whole_number:
        lower_extent_m = max(math.floor(extent_m / cell_width_m), 1) * cell_width_m
        raise ValueError(
            f"a region that is {extent_m:g} m wide cannot be divided into cells of {cell_width_m:g} m; the nearest widths"
            f" that can are {lower_extent_m:g} m and {lower_extent_m + cell_width_m:g} m.",
        )
    return num_cells


def resize_domain(
    domain: Domain,
    *,
    region_width_m: float | None = None,
    cell_width_m: float | None = None,
) -> Domain:
    """
    Make a domain with another width, or other cells; whatever is `None` stays as it is.

    `region_width_m` is the extent along x; the extent along y keeps its share of it, and the height stays. `cell_width_m` is for all three axes. The cells are only cubes if the height is a whole number of them; otherwise they are slightly taller or flatter.
    """
    for param_name, param in (
        ("region_width_m", region_width_m),
        ("cell_width_m", cell_width_m),
    ):
        validate_types.ensure_finite_scalar(
            param=param,
            param_name=param_name,
            allow_none=True,
            require_positive=True,
            allow_zero=False,
        )
    extent_x_m, extent_y_m, extent_z_m = domain.extents_m
    cell_width_x_m, cell_width_y_m, _ = domain.cell_widths_m
    num_cells_z = domain.num_cells[2]
    if region_width_m is not None:
        extent_y_m *= region_width_m / extent_x_m
        extent_x_m = region_width_m
    if cell_width_m is not None:
        cell_width_x_m = cell_width_m
        cell_width_y_m = cell_width_m
        num_cells_z = max(round(extent_z_m / cell_width_m), 1)
    return Domain(
        extents_m=(extent_x_m, extent_y_m, extent_z_m),
        num_cells=(
            _count_cells(
                extent_m=extent_x_m,
                cell_width_m=cell_width_x_m,
            ),
            _count_cells(
                extent_m=extent_y_m,
                cell_width_m=cell_width_y_m,
            ),
            num_cells_z,
        ),
    )


## } MODULE
