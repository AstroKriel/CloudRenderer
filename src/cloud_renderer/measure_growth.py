## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections import deque
from dataclasses import dataclass, field

## local
from cloud_renderer.grow_in_background import CloudFrame, SimulationSettings

##
## === GLOBAL PARAMS
##

## averages are over this many frames, so that they follow a change but do not jump about
MAX_RECENT_FRAMES: int = 20
## clouds that change at this part of the pace that was asked for keep up; timing is never exact
MIN_PACE_FRACTION: float = 0.95

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _TimedFrame:
    arrival_s: float
    cloud_time_s: float
    growing_time_s: float


@dataclass(frozen=True)
class GrowthTimes:
    """How quickly the most recent frames of growing clouds arrived, next to what `simulation_settings` ask for."""

    simulation_settings: SimulationSettings
    _recent_frames: deque[_TimedFrame] = field(
        default_factory=lambda: deque(maxlen=MAX_RECENT_FRAMES),
    )

    def add_frame(
        self,
        cloud_frame: CloudFrame,
        *,
        arrival_s: float,
    ) -> None:
        """Record a frame, with the reading of a clock when it was taken to be drawn."""
        self._recent_frames.append(
            _TimedFrame(
                arrival_s=arrival_s,
                cloud_time_s=cloud_frame.time_s,
                growing_time_s=cloud_frame.growing_time_s,
            ),
        )

    @property
    def growing_time_s(
        self,
    ) -> float | None:
        """The average time to grow the air from one frame to the next; `None` before the first frame."""
        num_recent_frames = len(self._recent_frames)
        if num_recent_frames == 0:
            return None
        return sum(_timed_frame.growing_time_s for _timed_frame in self._recent_frames) / num_recent_frames

    @property
    def real_time_multiple(
        self,
    ) -> float | None:
        """How many times faster than real clouds they change; `None` before the second frame."""
        num_recent_frames = len(self._recent_frames)
        if num_recent_frames < 2:
            return None
        first_timed_frame = self._recent_frames[0]
        last_timed_frame = self._recent_frames[-1]
        return (last_timed_frame.cloud_time_s -
                first_timed_frame.cloud_time_s) / (last_timed_frame.arrival_s - first_timed_frame.arrival_s)

    def describe(
        self,
        *,
        drawing_time_s: float | None,
    ) -> dict[str, str]:
        """Write the measurements as text, by name, and say what holds the clouds back; empty before the second frame."""
        if self.real_time_multiple is None or self.growing_time_s is None or drawing_time_s is None:
            return {}
        pace_is_kept = self.real_time_multiple >= MIN_PACE_FRACTION * self.simulation_settings.played_real_time_multiple
        if pace_is_kept:
            limit_text = "nothing, it keeps up"
        elif self.growing_time_s > drawing_time_s:
            limit_text = "growing"
        else:
            limit_text = "drawing"
        return {
            "growing time": f"{1000.0 * self.growing_time_s:.0f} ms per picture",
            "cloud speed": f"{self.real_time_multiple:.0f}x real time",
            "asked for": f"{self.simulation_settings.played_real_time_multiple:.0f}x real time",
            "held back by": limit_text,
        }


def describe_size(
    simulation_settings: SimulationSettings,
) -> dict[str, str]:
    """Write the size of the simulated region, and of its cells, as text, by name; for a rolling scene, that includes the part out of sight."""
    extent_x_m, extent_y_m, _ = simulation_settings.domain.extents_m
    num_cells_x, num_cells_y, num_cells_z = simulation_settings.domain.num_cells
    return {
        "simulated air": f"{extent_x_m:g} x {extent_y_m:g} m",
        "cell width": f"{simulation_settings.domain.cell_widths_m[0]:g} m",
        "cells": f"{num_cells_x} x {num_cells_y} x {num_cells_z}",
    }


## } MODULE
