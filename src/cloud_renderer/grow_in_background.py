## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import multiprocessing
import os
import queue
import time
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from types import TracebackType
from typing import Self

## third-party
import numba
import numpy

## personal
from heimdall import layer_errors, validate_types
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import (
    cloud_conditions,
    condense_water,
    heat_ground,
    move_air,
    show_grown_clouds,
)
from cloud_renderer.air_types import AirState
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.domain_types import Domain
from cloud_renderer.heat_ground import LandHeating

##
## === GLOBAL PARAMS
##

## the air may be this many frames ahead of the viewer, and then waits
MAX_WAITING_FRAMES: int = 2

##
## === DATA TYPES
##


@dataclass(frozen=True)
class GrowthPlan:
    """
    The region that clouds grow in, and how quickly time passes in it. To fast forward, change only `playback_multiple`.

    Fields
    ---
    - `domain`:
        Dividing the same region into cells half as wide takes about 16 times as long.

    - `frame_time_s`:
        How much time passes between two frames at the recommended pace, for the clouds, in s.

    - `speed_up`:
        How many times faster than real clouds they should change at the recommended pace; a slow computer may not reach it.

    - `playback_multiple`:
        How many times faster than the recommended pace to play: 1 is that pace, 4 is four times as fast, and 0.5 is slow motion. Each picture then skips ahead further. The clouds grow in the same small steps as ever, so they stay as accurate; once the computer cannot take those any faster, pictures come less often instead.

    - `land_heating`:
        The land that warms and moistens the air. Leave it out for ground that is the same everywhere.
    """

    domain: Domain = Domain(
        extents_m=(6400.0, 6400.0, 12_800.0),
        num_cells=(64, 64, 128),
    )
    frame_time_s: float = 10.0
    speed_up: float = 60.0
    playback_multiple: float = 1.0
    land_heating: LandHeating | None = None

    def __post_init__(
        self,
    ) -> None:
        for param_name, param in (
            ("frame_time_s", self.frame_time_s),
            ("speed_up", self.speed_up),
            ("playback_multiple", self.playback_multiple),
        ):
            validate_types.ensure_finite_scalar(
                param=param,
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )

    @property
    def played_frame_time_s(
        self,
    ) -> float:
        """How much time passes between two frames as they are played, for the clouds, in s."""
        return self.playback_multiple * self.frame_time_s

    @property
    def frame_wait_s(
        self,
    ) -> float:
        """How long a frame should stay in view, for the viewer, in s; the multiple changes how far frames are apart, not this."""
        return self.frame_time_s / self.speed_up


@dataclass(frozen=True)
class CloudFrame:
    """The liquid water in each cell at one time, in kg per kg of air."""

    time_s: float
    cloud_water_kg_per_kg: FloatArray


##
## === GROWING
##


def _grow_forever(
    *,
    conditions: CloudConditions,
    plan: GrowthPlan,
    start_state: AirState | None,
    frames: "Queue[CloudFrame | Exception]",
) -> None:
    """Keep the air moving, and hand over a frame at a time, until the process is stopped."""
    ## leave half of the computer to whoever draws the pictures
    numba.set_num_threads(
        max(
            numba.get_num_threads() // 2,
            1,
        ),
    )
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        domain=plan.domain,
    )
    even_drive = cloud_conditions.make_drive(conditions, atmosphere=atmosphere)
    drive = even_drive
    has_new_land = plan.land_heating is not None
    if start_state is None:
        state = cloud_conditions.start_uneven_air(
            conditions,
            atmosphere=atmosphere,
            seed=int.from_bytes(os.urandom(4)),
        )
    else:
        state = start_state
    has_started = False
    is_low = atmosphere.heights_m < 0.5 * conditions.tropopause_height_m
    ready_s = time.perf_counter()
    while True:
        if plan.land_heating is not None and has_new_land:
            drive = heat_ground.heat_from_land(
                even_drive,
                land_heating=plan.land_heating,
                domain=plan.domain,
                time_s=state.time_s,
            )
            has_new_land = plan.land_heating.belt is not None
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time_s=state.time_s + plan.played_frame_time_s,
            drive=drive,
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_theta_k=state.liquid_theta_k,
            total_water_kg_per_kg=state.total_water_kg_per_kg,
            atmosphere=atmosphere,
        )
        ## hurry through the time before the ground has made its first cloud
        has_started = has_started or float(
            numpy.max(cloud_water_kg_per_kg[:, :, is_low])
        ) > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
        if not has_started:
            continue
        ready_s += plan.frame_wait_s
        time.sleep(
            max(
                ready_s - time.perf_counter(),
                0.0,
            ),
        )
        ## when running late, do not rush the next frames to catch up
        ready_s = max(ready_s, time.perf_counter())
        frames.put(
            CloudFrame(
                time_s=state.time_s,
                cloud_water_kg_per_kg=cloud_water_kg_per_kg.astype(numpy.float64
                                                                   ),  # which is what pictures are drawn with
            ),
        )


def _grow_or_report_error(
    *,
    conditions: CloudConditions,
    plan: GrowthPlan,
    start_state: AirState | None,
    frames: "Queue[CloudFrame | Exception]",
) -> None:
    """Grow in a process of its own; an error is handed over like a frame, so that the viewer can say what it was."""
    try:
        _grow_forever(
            conditions=conditions,
            plan=plan,
            start_state=start_state,
            frames=frames,
        )
    except Exception as error:
        frames.put(error)
        raise


class BackgroundClouds:
    """
    Clouds that keep growing in another process, so that a window never has to wait for the air.

    Use it in a `with` block, which stops the growing at the end. They start from still air, or from `start_state` if there is one, which must fill the domain of the plan.
    """

    def __init__(
        self,
        conditions: CloudConditions,
        *,
        plan: GrowthPlan,
        start_state: AirState | None = None,
    ) -> None:
        if start_state is not None and start_state.liquid_theta_k.shape != plan.domain.num_cells:
            raise ValueError(
                f"`start_state` must have the cells of the plan, {plan.domain.num_cells}; got"
                f" {start_state.liquid_theta_k.shape}.",
            )
        ## a fresh process, because copying one that has already opened a window or started threads can hang
        context = multiprocessing.get_context("spawn")
        self._frames: Queue[CloudFrame | Exception] = context.Queue(maxsize=MAX_WAITING_FRAMES)
        self._process: BaseProcess = context.Process(
            target=_grow_or_report_error,
            kwargs={
                "conditions": conditions,
                "plan": plan,
                "start_state": start_state,
                "frames": self._frames,
            },
            daemon=True,
        )

    def __enter__(
        self,
    ) -> Self:
        self._process.start()
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._process.terminate()
        self._process.join()

    def take_frame(
        self,
    ) -> CloudFrame | None:
        """Return the next frame, or `None` if it is not ready; raise if the growing has failed."""
        ## ask this first: whatever a process hands over before it stops is then sure to be found below
        is_growing = self._process.is_alive()
        try:
            frame = self._frames.get_nowait()
        except queue.Empty:
            if is_growing:
                return None
            raise RuntimeError(
                f"the clouds stopped growing without an error; the exit code is {self._process.exitcode}.",
            ) from None
        if isinstance(frame, Exception):
            raise RuntimeError(
                layer_errors.add_context(
                    context="the clouds stopped growing.",
                    caused_by=frame,
                ),
            ) from frame
        return frame


## } MODULE
