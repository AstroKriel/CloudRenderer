## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections import deque
from dataclasses import dataclass, field

## personal
from hlidskjalf.views.save_performance import PerformanceValue

## local
from cloud_renderer.simulate_clouds import CloudFrame, SimulationSettings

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
    sim_time_s: float
    simulation_cost_s: float


@dataclass(frozen=True)
class CloudFrameTimes:
    """How quickly the most recent frames of the clouds arrived, next to what `simulation_settings` ask for."""

    simulation_settings: SimulationSettings
    _recent_frames: deque[_TimedFrame] = field(default_factory=lambda: deque(maxlen=MAX_RECENT_FRAMES))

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
                sim_time_s=cloud_frame.sim_time_s,
                simulation_cost_s=cloud_frame.simulation_cost_s,
            ),
        )

    @property
    def simulation_cost_s(
        self,
    ) -> float | None:
        """The average time to simulate the air from one frame to the next; `None` before the first frame."""
        num_recent_frames = len(self._recent_frames)
        if num_recent_frames == 0:
            return None
        return sum(_timed_frame.simulation_cost_s for _timed_frame in self._recent_frames) / num_recent_frames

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
        return (last_timed_frame.sim_time_s -
                first_timed_frame.sim_time_s) / (last_timed_frame.arrival_s - first_timed_frame.arrival_s)

    def _find_limit(
        self,
        *,
        drawing_time_s: float | None,
    ) -> str | None:
        """Say what holds the clouds back, or `nothing`; `None` before the second frame."""
        if self.real_time_multiple is None or self.simulation_cost_s is None or drawing_time_s is None:
            return None
        pace_is_kept = self.real_time_multiple >= MIN_PACE_FRACTION * self.simulation_settings.played_real_time_multiple
        if pace_is_kept:
            return "nothing"
        elif self.simulation_cost_s > drawing_time_s:
            return "simulation"
        else:
            return "rendering"

    def measure(
        self,
        *,
        drawing_time_s: float | None,
    ) -> dict[str, PerformanceValue]:
        """Give the measurements as numbers, by name and unit, with what holds the clouds back; the names are always the same."""
        if self.simulation_cost_s is None:
            simulation_cost_ms = None
        else:
            simulation_cost_ms = 1000.0 * self.simulation_cost_s
        return {
            "simulation_cost_ms": simulation_cost_ms,
            "real_time_multiple": self.real_time_multiple,
            "target_real_time_multiple": self.simulation_settings.played_real_time_multiple,
            "limited_by": self._find_limit(drawing_time_s=drawing_time_s),
        }

    def describe(
        self,
        *,
        drawing_time_s: float | None,
    ) -> dict[str, str]:
        """Write the measurements as text, by name, and say what holds the clouds back; empty before the second frame."""
        limit_text = self._find_limit(drawing_time_s=drawing_time_s)
        if self.real_time_multiple is None or self.simulation_cost_s is None or limit_text is None:
            return {}
        if limit_text == "nothing":
            limit_text = "nothing (target speed reached)"
        return {
            "simulation cost": f"{1000.0 * self.simulation_cost_s:.0f} ms per frame",
            "speed": f"{self.real_time_multiple:.0f}x real time",
            "target speed": f"{self.simulation_settings.played_real_time_multiple:.0f}x real time",
            "limited by": limit_text,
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


def measure_size(
    simulation_settings: SimulationSettings,
) -> dict[str, PerformanceValue]:
    """Give the same sizes as `describe_size` as numbers, by name and unit."""
    extent_x_m, extent_y_m, _ = simulation_settings.domain.extents_m
    num_cells_x, num_cells_y, num_cells_z = simulation_settings.domain.num_cells
    return {
        "extent_x_m": extent_x_m,
        "extent_y_m": extent_y_m,
        "cell_width_m": simulation_settings.domain.cell_widths_m[0],
        "num_cells_x": num_cells_x,
        "num_cells_y": num_cells_y,
        "num_cells_z": num_cells_z,
    }


## } MODULE
