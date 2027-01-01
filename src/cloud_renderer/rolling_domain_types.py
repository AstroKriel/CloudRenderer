## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass

## personal
from heimdall import validate_types

## local
from cloud_renderer.domain_types import Distortion, Domain

##
## === GLOBAL PARAMS
##

## by then, the pattern of the clouds has a correlation of about 0.25 with the one that left the view; after 5 minutes it
## is still 0.6, and after 20 minutes 0.1. This hardly depends on the type of cloud, or on the length of the ring
MIN_GHOST_TIME_S: float = 600.0

##
## === DATA TYPES
##


@dataclass(frozen=True)
class RollingDomain:
    """
    A view that moves along a closed ring of air, so that the landscape and clouds pass by.

    The ring is longer than the view. The part that is out of sight is the ghost zone: clouds that leave the view at one end change there, for as long as `ghost_time_s`, before that air enters at the other end. All of the ring is simulated all of the time, so a longer ghost zone costs more, but the clouds that come back look less like the ones that left. About 10 minutes out of sight is enough.

    Fields
    ---
    - `view_domain`:
        The region in view. It moves along x.

    - `ghost_length_m`:
        How far the ghost zone reaches along x, in m; a whole number of cells. With 0, clouds that leave come straight back.

    - `speed_m_per_s`:
        How fast the landscape and clouds pass by, towards -x, in m/s.
    """

    view_domain: Domain
    ghost_length_m: float = 3200.0
    speed_m_per_s: float = 5.0

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.ghost_length_m,
            param_name="ghost_length_m",
            require_positive=True,
            allow_zero=True,
        )
        validate_types.ensure_finite_scalar(
            param=self.speed_m_per_s,
            param_name="speed_m_per_s",
            require_positive=True,
            allow_zero=False,
        )
        cell_width_m = self.view_domain.cell_widths_m[0]
        length_is_whole_number = math.isclose(
            self.num_ghost_cells * cell_width_m,
            self.ghost_length_m,
            abs_tol=1e-6 * cell_width_m,
        )
        if not length_is_whole_number:
            raise ValueError(
                f"`ghost_length_m` must be a whole number of cells, which are {cell_width_m} m long; got"
                f" {self.ghost_length_m} m.",
            )

    @property
    def num_ghost_cells(
        self,
    ) -> int:
        return round(self.ghost_length_m / self.view_domain.cell_widths_m[0])

    @property
    def ghost_time_s(
        self,
    ) -> float:
        """How long air stays out of sight, in s."""
        return self.ghost_length_m / self.speed_m_per_s

    @property
    def air_domain(
        self,
    ) -> Domain:
        """The whole ring, which is what the air is simulated in; its sides are joined already."""
        extent_x_m, extent_y_m, extent_z_m = self.view_domain.extents_m
        num_cells_x, num_cells_y, num_cells_z = self.view_domain.num_cells
        return Domain(
            extents_m=(extent_x_m + self.ghost_length_m, extent_y_m, extent_z_m),
            num_cells=(num_cells_x + self.num_ghost_cells, num_cells_y, num_cells_z),
        )


##
## === CHECKS
##


def describe_repetition(
    rolling_domain: RollingDomain,
) -> list[Distortion]:
    """Say so if clouds come back into view before they have changed much; empty if they do not."""
    if rolling_domain.ghost_time_s >= MIN_GHOST_TIME_S:
        return []
    else:
        return [
            Distortion(
                problem=f"ghost zone too short: {rolling_domain.ghost_length_m:.0f} m",
                effect="same clouds come back into view before they have changed much",
                fix=(
                    f"set `ghost_length_m` to at least {rolling_domain.speed_m_per_s * MIN_GHOST_TIME_S:.0f},"
                    " in view_rolling_scene.py"
                ),
            ),
        ]


## } MODULE
