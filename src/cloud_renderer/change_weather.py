## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

from dataclasses import dataclass

## third-party
import numpy

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import (
    condense_water,
    condition_types,
    generate_atmospheres,
    prepare_air,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === DATA TYPES
##


@dataclass(frozen=True)
class WeatherPattern:
    """
    How the weather changes while a scene runs. All times are for the clouds, so fast forwarding shortens them for the viewer.

    Fields
    ---
    - `condition_options`:
        The conditions to choose from at random; at least two different ones. The next choice always differs from the last.

    - `change_time_s`:
        How long a change takes, in s. Clouds need up to about an hour more to grow as tall as the new weather lets them. With half an hour, going from cumulus congestus to cumulus humilis covered over half of the sky for a while.

    - `steady_time_s`:
        How long the weather stays the same between two random changes, in s.

    - `seed`:
        The same seed gives the same choices; `None` gives new ones each time.
    """

    condition_options: tuple[CloudConditions, ...] = tuple(condition_types.CLOUD_TYPES.values())
    change_time_s: float = 3600.0
    steady_time_s: float = 7200.0
    seed: int | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.change_time_s,
            param_name="change_time_s",
            require_positive=True,
            allow_zero=False,
        )
        validate_types.ensure_finite_scalar(
            param=self.steady_time_s,
            param_name="steady_time_s",
            require_positive=True,
            allow_zero=True,
        )
        num_different_conditions = len(set(self.condition_options))
        if num_different_conditions < 2:
            raise ValueError(
                f"`condition_options` must hold at least two different conditions; got {num_different_conditions}.",
            )


@dataclass(frozen=True)
class Weather:
    """
    What acts on the air at one time, and what it relaxes towards.

    Fields
    ---
    - `surface_pressure_pa`:
        In Pa; `atmosphere` only has the pressure in the middle of each layer.
    """

    atmosphere: Atmosphere
    forcing: Forcing
    surface_pressure_pa: float


##
## === WEATHER IN BETWEEN
##


def generate_weather(
    cloud_conditions: CloudConditions,
    *,
    domain: Domain,
) -> Weather:
    atmosphere = prepare_air.generate_atmosphere(
        cloud_conditions,
        domain=domain,
    )
    return Weather(
        atmosphere=atmosphere,
        forcing=prepare_air.create_forcing(cloud_conditions, atmosphere=atmosphere),
        surface_pressure_pa=cloud_conditions.surface_pressure_pa,
    )


def _compute_saturation_profile(
    atmosphere: Atmosphere,
) -> FloatArray:
    return condense_water.compute_saturation_profile(
        temperatures_k=atmosphere.potential_temperature_k * atmosphere.temperature_ratio,
        pressures_pa=atmosphere.pressure_pa,
    )


def _blend_atmospheres(
    *,
    start_weather: Weather,
    end_weather: Weather,
    end_fraction: float,
    surface_pressure_pa: float,
) -> Atmosphere:
    """
    Mix temperature and relative humidity, and work out the water from them.

    Mixing the water itself would make fog, as breath does on a cold day: cold air holds so much less water that a mix of two clear airs can be cloudy.
    """
    start_atmosphere, end_atmosphere = start_weather.atmosphere, end_weather.atmosphere
    start_fraction = 1.0 - end_fraction
    potential_temperature_k = (
        start_fraction * start_atmosphere.potential_temperature_k +
        end_fraction * end_atmosphere.potential_temperature_k
    )
    ## the water changes the pressure by so little that this mix is close enough for the humidity
    mixed_atmosphere = generate_atmospheres.compute_hydrostatic_atmosphere(
        potential_temperature_k=potential_temperature_k,
        total_water_kg_per_kg=start_fraction * start_atmosphere.total_water_kg_per_kg +
        end_fraction * end_atmosphere.total_water_kg_per_kg,
        surface_pressure_pa=surface_pressure_pa,
        domain=start_atmosphere.domain,
    )
    start_relative_humidities, end_relative_humidities = (
        _atmosphere.total_water_kg_per_kg / _compute_saturation_profile(_atmosphere)
        for _atmosphere in (start_atmosphere, end_atmosphere)
    )
    relative_humidities = start_fraction * start_relative_humidities + end_fraction * end_relative_humidities
    return generate_atmospheres.compute_hydrostatic_atmosphere(
        potential_temperature_k=potential_temperature_k,
        total_water_kg_per_kg=relative_humidities * _compute_saturation_profile(mixed_atmosphere),
        surface_pressure_pa=surface_pressure_pa,
        domain=start_atmosphere.domain,
    )


def blend_weather(
    *,
    start_weather: Weather,
    end_weather: Weather,
    end_fraction: float,
) -> Weather:
    """Find the weather between two others; an `end_fraction` of 0 gives the first, and 1 the second."""
    validate_types.ensure_in_bounds(
        param=end_fraction,
        param_name="end_fraction",
        min_value=0.0,
        max_value=1.0,
    )
    if end_fraction == 0.0:
        return start_weather
    elif end_fraction == 1.0:
        return end_weather
    else:
        start_fraction = 1.0 - end_fraction
        start_forcing, end_forcing = start_weather.forcing, end_weather.forcing
        surface_pressure_pa = (
            start_fraction * start_weather.surface_pressure_pa +
            end_fraction * end_weather.surface_pressure_pa
        )
        return Weather(
            atmosphere=_blend_atmospheres(
                start_weather=start_weather,
                end_weather=end_weather,
                end_fraction=end_fraction,
                surface_pressure_pa=surface_pressure_pa,
            ),
            forcing=Forcing(
                ground_heating_w_per_m2=start_fraction * start_forcing.ground_heating_w_per_m2 +
                end_fraction * end_forcing.ground_heating_w_per_m2,
                ground_evaporation_w_per_m2=start_fraction * start_forcing.ground_evaporation_w_per_m2 +
                end_fraction * end_forcing.ground_evaporation_w_per_m2,
                relaxation_time_s=start_fraction * start_forcing.relaxation_time_s +
                end_fraction * end_forcing.relaxation_time_s,
                average_wind_m_per_s=start_fraction * start_forcing.average_wind_m_per_s +
                end_fraction * end_forcing.average_wind_m_per_s,
            ),
            surface_pressure_pa=surface_pressure_pa,
        )


##
## === AIR THAT FOLLOWS
##


def adjust_air_to_weather(
    flow_fields: FlowFields,
    *,
    old_weather: Weather,
    new_weather: Weather,
) -> FlowFields:
    """
    Change each layer of air as a whole, by as much as the weather changed. This stands in for air that blows in from elsewhere.

    The relaxation alone would lag behind by its relaxation time, and by different amounts for heat and water. High up, where the types of weather differ by 30 K, that covered the whole sky in cloud for hours. The water is scaled rather than shifted, which keeps the relative humidity and never makes it negative.
    """
    old_atmosphere, new_atmosphere = old_weather.atmosphere, new_weather.atmosphere
    number_type = flow_fields.liquid_potential_temperature_k.dtype
    water_factors = numpy.divide(
        new_atmosphere.total_water_kg_per_kg,
        old_atmosphere.total_water_kg_per_kg,
        out=numpy.ones_like(new_atmosphere.total_water_kg_per_kg),
        where=old_atmosphere.total_water_kg_per_kg > 0.0,
    )
    potential_temperature_shifts_k = (
        new_atmosphere.potential_temperature_k - old_atmosphere.potential_temperature_k
    )
    wind_shifts_m_per_s = new_weather.forcing.average_wind_m_per_s - old_weather.forcing.average_wind_m_per_s
    return dataclasses.replace(
        flow_fields,
        velocity_m_per_s=Velocity(
            x_faces=flow_fields.velocity_m_per_s.x_faces + wind_shifts_m_per_s.astype(number_type),
            y_faces=flow_fields.velocity_m_per_s.y_faces,
            z_faces=flow_fields.velocity_m_per_s.z_faces,
        ),
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k +
        potential_temperature_shifts_k.astype(number_type),
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg * water_factors.astype(number_type),
    )


class ChangingWeather:
    """
    Weather that changes when asked to, or at random; it starts out steady.

    Before each stretch of time, call `advance`, and grow the air with the `atmosphere` and the `forcing` of `weather`.
    """

    def __init__(
        self,
        cloud_conditions: CloudConditions,
        *,
        domain: Domain,
        weather_pattern: WeatherPattern,
    ) -> None:
        self.weather_pattern: WeatherPattern = weather_pattern
        self.domain: Domain = domain
        ## where the weather is, or where it is on its way to
        self.cloud_conditions: CloudConditions = cloud_conditions
        self.weather: Weather = generate_weather(cloud_conditions, domain=domain)
        self.has_random_weather: bool = False
        self._start_weather: Weather = self.weather
        self._end_weather: Weather = self.weather
        ## the first moment of the current stretch of steady weather, which may be in the future
        self._steady_from_s: float = 0.0
        self._random_generator: numpy.random.Generator = numpy.random.default_rng(weather_pattern.seed)

    @property
    def is_changing(
        self,
    ) -> bool:
        return self.weather is not self._end_weather

    def _start_change(
        self,
        *,
        cloud_conditions: CloudConditions,
        sim_time_s: float,
    ) -> None:
        self.cloud_conditions = cloud_conditions
        self._start_weather = self.weather
        self._end_weather = generate_weather(cloud_conditions, domain=self.domain)
        self._steady_from_s = sim_time_s + self.weather_pattern.change_time_s

    def _start_random_change(
        self,
        sim_time_s: float,
    ) -> None:
        other_condition_options = [
            _condition_option for _condition_option in self.weather_pattern.condition_options
            if _condition_option != self.cloud_conditions
        ]
        option_index = int(self._random_generator.integers(len(other_condition_options)))
        self._start_change(
            cloud_conditions=other_condition_options[option_index],
            sim_time_s=sim_time_s,
        )

    def request_conditions(
        self,
        cloud_conditions: CloudConditions,
        *,
        sim_time_s: float,
    ) -> None:
        """Start moving to some conditions at `sim_time_s`, from wherever the weather is by then, and stay there."""
        self.has_random_weather = False
        if cloud_conditions != self.cloud_conditions:
            self._start_change(
                cloud_conditions=cloud_conditions,
                sim_time_s=sim_time_s,
            )

    def request_random_weather(
        self,
        *,
        sim_time_s: float,
        starts_now: bool = True,
    ) -> None:
        """Keep changing at random; the first change starts at `sim_time_s`, or after the usual steady time if not `starts_now`."""
        self.has_random_weather = True
        if starts_now:
            self._start_random_change(sim_time_s)

    def advance(
        self,
        flow_fields: FlowFields,
    ) -> FlowFields:
        """Bring the weather to the time of `flow_fields`, and return the air changed along with it."""
        steady_until_s = self._steady_from_s + self.weather_pattern.steady_time_s
        if self.has_random_weather and not self.is_changing and flow_fields.sim_time_s >= steady_until_s:
            self._start_random_change(flow_fields.sim_time_s)
        if not self.is_changing:
            return flow_fields
        else:
            remaining_fraction = (
                self._steady_from_s - flow_fields.sim_time_s
            ) / self.weather_pattern.change_time_s
            old_weather = self.weather
            self.weather = blend_weather(
                start_weather=self._start_weather,
                end_weather=self._end_weather,
                end_fraction=min(max(1.0 - remaining_fraction, 0.0), 1.0),
            )
            return adjust_air_to_weather(
                flow_fields,
                old_weather=old_weather,
                new_weather=self.weather,
            )


## } MODULE
