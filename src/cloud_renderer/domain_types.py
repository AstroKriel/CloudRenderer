## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## personal
from heimdall import validate_types
from hlidskjalf.vector_operators import Vector

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Domain:
    """
    The region that the air is simulated in: how far it reaches, and how finely it is divided, along x, y, and z.

    The two are separate choices, so the same number of cells can go over a large region, or be concentrated on a small one.

    Fields
    ---
    - `extents_m`:
        In m, from one side to the other, and from the ground to the top. Clouds are shaped by the sides once the region is narrower than about 3 km, and need a region that is taller than they can rise; see `cloud_conditions.estimate_cloud_top`.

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


## } MODULE
