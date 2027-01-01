## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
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
    condense_water,
    heat_ground,
    move_air,
    prepare_air,
    show_grown_clouds,
)
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.change_weather import (
    ChangingWeather,
    Weather,
    WeatherPattern,
)
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.heat_ground import LandscapeHeating

## a core that waits for the others normally keeps spinning, which slows down whoever else draws or grows at the time; let it
## sleep instead. This is read when the first compiled loop starts, and the process that grows the clouds inherits it
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

##
## === GLOBAL PARAMS
##

## frames that find this many waiting are skipped
MAX_WAITING_FRAMES: int = 1

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SimulationSettings:
    """
    How to simulate the clouds: the region that they grow in, and how quickly time passes in it. To fast forward, change only `playback_multiple`.

    Fields
    ---
    - `domain`:
        Dividing the same region into cells half as wide takes about 16 times as long.

    - `frame_time_s`:
        How much time passes between two frames at the recommended pace, for the clouds, in s.

    - `real_time_multiple`:
        How many times faster than real clouds they should change at the recommended pace; a slow computer may not reach it.

    - `playback_multiple`:
        How many times faster than the recommended pace to play: 1 is that pace, 4 is four times as fast, and 0.5 is slow motion. Each picture then skips ahead further. The clouds grow in the same small steps as ever, so they stay as accurate; once the computer cannot take those any faster, pictures come less often instead.

    - `landscape_heating`:
        The landscape that warms and moistens the air. Leave it out for ground that is the same everywhere.

    - `weather_pattern`:
        How quickly the weather changes, once it is asked to.
    """

    domain: Domain = Domain(
        extents_m=(6400.0, 6400.0, 12_800.0),
        num_cells=(64, 64, 128),
    )
    frame_time_s: float = 10.0
    real_time_multiple: float = 60.0
    playback_multiple: float = 1.0
    landscape_heating: LandscapeHeating | None = None
    weather_pattern: WeatherPattern = WeatherPattern()

    def __post_init__(
        self,
    ) -> None:
        for param_name, param in (
            ("frame_time_s", self.frame_time_s),
            ("real_time_multiple", self.real_time_multiple),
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
    def played_real_time_multiple(
        self,
    ) -> float:
        """How many times faster than real clouds they should change, with the multiple."""
        return self.playback_multiple * self.real_time_multiple

    @property
    def frame_duration_s(
        self,
    ) -> float:
        """How long a frame should stay in view, for the viewer, in s; the multiple changes how far frames are apart, not this."""
        return self.frame_time_s / self.real_time_multiple


@dataclass(frozen=True)
class CloudFrame:
    """
    The clouds at one time.

    Fields
    ---
    - `cloud_water_kg_per_kg`:
        The droplets and ice in each cell, in kg per kg of air.

    - `atmosphere`:
        The still air at this time, which changes with the weather.

    - `cloud_conditions`, `is_changing`:
        The weather, or the weather that it is on its way to if it is still changing.

    - `growing_time_s`:
        How long the computer took to grow the air since the last frame that was not skipped, in s, without any waiting.
    """

    sim_time_s: float
    cloud_water_kg_per_kg: FloatArray
    atmosphere: Atmosphere
    cloud_conditions: CloudConditions
    is_changing: bool
    growing_time_s: float


@dataclass(frozen=True)
class WeatherRequest:
    """Ask for some conditions, or for changes at random if `cloud_conditions` is `None`."""

    cloud_conditions: CloudConditions | None


##
## === GROWING
##


def _compute_max_frames_together(
    simulation_settings: SimulationSettings,
) -> int:
    """Compute how many frames fit in the longest step that air can take; at least 1."""
    return max(int(move_air.MAX_TIME_STEP_S / simulation_settings.played_frame_time_s), 1)


def compute_num_frames_together(
    simulation_settings: SimulationSettings,
    *,
    growing_time_s: float,
) -> int:
    """
    Compute how many frames to grow as one, given that the last ones took `growing_time_s`; 1 on a computer that keeps up.

    Air cannot always take the longest step, and each frame ends with a shorter one. On a computer that falls behind, longer frames waste less on those, so the clouds change faster in fewer pictures. A frame is never stretched beyond the longest step.
    """
    num_late_frames = math.ceil(growing_time_s / simulation_settings.frame_duration_s)
    return min(max(num_late_frames, 1), _compute_max_frames_together(simulation_settings))


def _take_weather_requests(
    *,
    weather_requests: "Queue[WeatherRequest]",
    changing_weather: ChangingWeather,
    sim_time_s: float,
) -> None:
    while True:
        try:
            weather_request = weather_requests.get_nowait()
        except queue.Empty:
            return
        if weather_request.cloud_conditions is None:
            changing_weather.request_random_weather(sim_time_s=sim_time_s)
        else:
            changing_weather.request_conditions(weather_request.cloud_conditions, sim_time_s=sim_time_s)


def _create_changing_weather(
    *,
    cloud_conditions: CloudConditions,
    simulation_settings: SimulationSettings,
    has_random_weather: bool,
) -> ChangingWeather:
    changing_weather = ChangingWeather(
        cloud_conditions,
        domain=simulation_settings.domain,
        weather_pattern=simulation_settings.weather_pattern,
    )
    if has_random_weather:
        changing_weather.request_random_weather(
            sim_time_s=0.0,
            starts_now=False,
        )
    return changing_weather


def _create_forcing(
    *,
    weather: Weather,
    simulation_settings: SimulationSettings,
    sim_time_s: float,
) -> Forcing:
    """Let the landscape of `simulation_settings`, if it has any, spread the heat and the vapour of the weather unevenly."""
    if simulation_settings.landscape_heating is None:
        return weather.forcing
    else:
        return heat_ground.generate_heat_from_landscape(
            weather.forcing,
            landscape_heating=simulation_settings.landscape_heating,
            domain=simulation_settings.domain,
            sim_time_s=sim_time_s,
        )


def _grow_forever(
    *,
    cloud_conditions: CloudConditions,
    simulation_settings: SimulationSettings,
    has_random_weather: bool,
    weather_requests: "Queue[WeatherRequest]",
    cloud_frames: "Queue[CloudFrame | Exception]",
) -> None:
    """
    Keep the air moving, and hand over a frame at a time, until the process is stopped.

    While the viewer has not taken the last frame yet, new ones are skipped. A picture that takes long to draw then makes the motion less smooth, but does not hold the clouds back.
    """
    ## leave half of the computer to whoever draws the pictures
    num_threads = max(numba.get_num_threads() // 2, 1)
    numba.set_num_threads(num_threads)
    changing_weather = _create_changing_weather(
        cloud_conditions=cloud_conditions,
        simulation_settings=simulation_settings,
        has_random_weather=has_random_weather,
    )
    weather = changing_weather.weather
    if simulation_settings.landscape_heating is None:
        has_moving_landscape = False
    else:
        has_moving_landscape = simulation_settings.landscape_heating.rolling_domain is not None
    flow_fields = prepare_air.generate_perturbed_air(
        cloud_conditions,
        atmosphere=weather.atmosphere,
        seed=int.from_bytes(os.urandom(4)),
    )
    forcing = _create_forcing(
        weather=weather,
        simulation_settings=simulation_settings,
        sim_time_s=flow_fields.sim_time_s,
    )
    has_started = False
    layer_is_low = weather.atmosphere.heights_m < 0.5 * cloud_conditions.tropopause_height_m
    growing_time_s = 0.0
    ## nobody sees the air before its first cloud, so take long steps until then
    num_frames_together = _compute_max_frames_together(simulation_settings)
    ready_s = time.perf_counter()
    while True:
        start_s = time.perf_counter()
        _take_weather_requests(
            weather_requests=weather_requests,
            changing_weather=changing_weather,
            sim_time_s=flow_fields.sim_time_s,
        )
        flow_fields = changing_weather.advance(flow_fields)
        has_new_weather = changing_weather.weather is not weather
        weather = changing_weather.weather
        if has_moving_landscape or has_new_weather:
            forcing = _create_forcing(
                weather=weather,
                simulation_settings=simulation_settings,
                sim_time_s=flow_fields.sim_time_s,
            )
        flow_fields = move_air.advance_until(
            flow_fields,
            atmosphere=weather.atmosphere,
            end_time_s=flow_fields.sim_time_s + num_frames_together * simulation_settings.played_frame_time_s,
            forcing=forcing,
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
            total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
            atmosphere=weather.atmosphere,
        )
        ## hurry through the time before the ground has made its first cloud
        max_low_water_kg_per_kg = float(numpy.max(cloud_water_kg_per_kg[:, :, layer_is_low]))
        has_started = has_started or max_low_water_kg_per_kg > show_grown_clouds.MIN_CLOUD_WATER_KG_PER_KG
        if not has_started:
            continue
        latest_growing_time_s = time.perf_counter() - start_s
        growing_time_s += latest_growing_time_s
        ready_s += num_frames_together * simulation_settings.frame_duration_s
        num_frames_together = compute_num_frames_together(
            simulation_settings,
            growing_time_s=latest_growing_time_s,
        )
        wait_time_s = max(ready_s - time.perf_counter(), 0.0)
        time.sleep(wait_time_s)
        ## when running late, do not rush the next frames to catch up
        ready_s = max(ready_s, time.perf_counter())
        if cloud_frames.full():
            continue
        cloud_frames.put(
            CloudFrame(
                sim_time_s=flow_fields.sim_time_s,
                ## pictures are drawn with 64-bit numbers
                cloud_water_kg_per_kg=cloud_water_kg_per_kg.astype(numpy.float64),
                atmosphere=weather.atmosphere,
                cloud_conditions=changing_weather.cloud_conditions,
                is_changing=changing_weather.is_changing,
                growing_time_s=growing_time_s,
            ),
        )
        growing_time_s = 0.0


def _grow_or_report_error(
    *,
    cloud_conditions: CloudConditions,
    simulation_settings: SimulationSettings,
    has_random_weather: bool,
    weather_requests: "Queue[WeatherRequest]",
    cloud_frames: "Queue[CloudFrame | Exception]",
) -> None:
    """Grow in a process of its own; an error is handed over like a frame, so that the viewer can say what it was."""
    try:
        _grow_forever(
            cloud_conditions=cloud_conditions,
            simulation_settings=simulation_settings,
            has_random_weather=has_random_weather,
            weather_requests=weather_requests,
            cloud_frames=cloud_frames,
        )
    except Exception as error:
        cloud_frames.put(error)
        raise


class CloudSimulation:
    """
    A simulation that keeps clouds growing. It runs in a process of its own, so that a window never has to wait for it.

    Use it in a `with` block, which stops the growing at the end. The weather stays as `cloud_conditions` say, until it is asked to change. With `has_random_weather` it changes by itself, for the first time after the usual steady time.
    """

    def __init__(
        self,
        cloud_conditions: CloudConditions,
        *,
        simulation_settings: SimulationSettings,
        has_random_weather: bool = False,
    ) -> None:
        ## a fresh process, because copying one that has already opened a window or started threads can hang
        context = multiprocessing.get_context("spawn")
        self._cloud_frames: Queue[CloudFrame | Exception] = context.Queue(maxsize=MAX_WAITING_FRAMES)
        self._weather_requests: Queue[WeatherRequest] = context.Queue()
        self._process: BaseProcess = context.Process(
            target=_grow_or_report_error,
            kwargs={
                "cloud_conditions": cloud_conditions,
                "simulation_settings": simulation_settings,
                "has_random_weather": has_random_weather,
                "weather_requests": self._weather_requests,
                "cloud_frames": self._cloud_frames,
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

    def request_conditions(
        self,
        cloud_conditions: CloudConditions,
    ) -> None:
        """Let the weather move to some conditions, and stay there."""
        self._weather_requests.put(WeatherRequest(cloud_conditions))

    def request_random_weather(
        self,
    ) -> None:
        """Let the weather start changing at random right away, and keep doing so."""
        self._weather_requests.put(WeatherRequest(None))

    def take_frame(
        self,
    ) -> CloudFrame | None:
        """Return the next frame, or `None` if it is not ready; raise if the growing has failed."""
        ## ask this first: whatever a process hands over before it stops is then sure to be found below
        is_growing = self._process.is_alive()
        try:
            cloud_frame = self._cloud_frames.get_nowait()
        except queue.Empty:
            if is_growing:
                return None
            raise RuntimeError(
                f"the clouds stopped growing without an error; the exit code is {self._process.exitcode}.",
            ) from None
        if isinstance(cloud_frame, Exception):
            raise RuntimeError(
                layer_errors.add_context(
                    context="the clouds stopped growing.",
                    caused_by=cloud_frame,
                ),
            ) from cloud_frame
        return cloud_frame


## } MODULE
