## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import unittest

## third-party
import numpy

## local
from cloud_renderer import (
    change_weather,
    condense_water,
    condition_types,
    prepare_air,
)
from cloud_renderer.change_weather import (
    ChangingWeather,
    Weather,
    WeatherPattern,
)
from cloud_renderer.condition_types import CloudConditions
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === HELPERS
##

DOMAIN: Domain = Domain(
    extents_m=(800.0, 800.0, 12_800.0),
    num_cells=(8, 8, 64),
)
WEATHER_PATTERN: WeatherPattern = WeatherPattern(
    change_time_s=600.0,
    steady_time_s=1200.0,
    seed=3,
)
HUMILIS_WEATHER: Weather = change_weather.generate_weather(condition_types.CUMULUS_HUMILIS, domain=DOMAIN)
CUMULUS_CONGESTUS_WEATHER: Weather = change_weather.generate_weather(
    condition_types.CUMULUS_CONGESTUS,
    domain=DOMAIN,
)


def compute_relative_humidities(
    atmosphere: Atmosphere,
) -> numpy.ndarray:
    return atmosphere.total_water_kg_per_kg / condense_water.compute_saturation_profile(
        temperatures_k=atmosphere.potential_temperature_k * atmosphere.temperature_ratio,
        pressures_pa=atmosphere.pressure_pa,
    )


def list_random_choices(
    weather_pattern: WeatherPattern,
) -> list[CloudConditions]:
    """Follow the weather for a while, one minute at a time, and note each new choice; the air itself stands still."""
    changing_weather = ChangingWeather(
        condition_types.CUMULUS_MEDIOCRIS,
        domain=DOMAIN,
        weather_pattern=weather_pattern,
    )
    changing_weather.request_random_weather(
        sim_time_s=0.0,
        starts_now=False,
    )
    flow_fields = prepare_air.generate_perturbed_air(
        condition_types.CUMULUS_MEDIOCRIS,
        atmosphere=changing_weather.weather.atmosphere,
    )
    choices = [changing_weather.cloud_conditions]
    for minute in range(150):
        flow_fields = changing_weather.advance(
            dataclasses.replace(
                flow_fields,
                sim_time_s=60.0 * minute,
            ),
        )
        if changing_weather.cloud_conditions != choices[-1]:
            choices.append(changing_weather.cloud_conditions)
    return choices


##
## === TEST SUITE
##


class TestWeatherPattern(unittest.TestCase):

    def test_one_option_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(
                ValueError,
                "`condition_options` must hold at least two different conditions; got 1",
        ):
            WeatherPattern(
                condition_options=(condition_types.CUMULUS_MEDIOCRIS, condition_types.CUMULUS_MEDIOCRIS),
            )

    def test_change_without_duration_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`change_time_s`"):
            WeatherPattern(change_time_s=0.0)


class TestBlendWeather(unittest.TestCase):

    def test_ends_are_approached_smoothly(
        self,
    ) -> None:
        for end_fraction, weather in ((1e-9, HUMILIS_WEATHER), (1.0 - 1e-9, CUMULUS_CONGESTUS_WEATHER)):
            blended_weather = change_weather.blend_weather(
                start_weather=HUMILIS_WEATHER,
                end_weather=CUMULUS_CONGESTUS_WEATHER,
                end_fraction=end_fraction,
            )
            for name in (
                    "potential_temperature_k",
                    "total_water_kg_per_kg",
                    "pressure_pa",
                    "densities_kg_per_m3",
            ):
                numpy.testing.assert_allclose(
                    getattr(blended_weather.atmosphere, name),
                    getattr(weather.atmosphere, name),
                    rtol=1e-6,
                )

    def test_relative_humidity_stays_between_the_two(
        self,
    ) -> None:
        """Mixing the water instead of the humidity fails this: the air high up becomes cloudy on the way."""
        all_relative_humidities = [
            compute_relative_humidities(_weather.atmosphere) for _weather in (
                HUMILIS_WEATHER,
                change_weather.blend_weather(
                    start_weather=HUMILIS_WEATHER,
                    end_weather=CUMULUS_CONGESTUS_WEATHER,
                    end_fraction=0.5,
                ),
                CUMULUS_CONGESTUS_WEATHER,
            )
        ]
        largest_relative_humidities = numpy.maximum(all_relative_humidities[0], all_relative_humidities[2])
        smallest_relative_humidities = numpy.minimum(all_relative_humidities[0], all_relative_humidities[2])
        self.assertTrue(numpy.all(all_relative_humidities[1] < largest_relative_humidities + 0.005))
        self.assertTrue(numpy.all(all_relative_humidities[1] > smallest_relative_humidities - 0.005))

    def test_cirrus_layer_can_fade_in(
        self,
    ) -> None:
        dry_weather = change_weather.generate_weather(
            dataclasses.replace(condition_types.CUMULUS_HUMILIS, cirrus_layer=None),
            domain=DOMAIN,
        )
        blended_weather = change_weather.blend_weather(
            start_weather=dry_weather,
            end_weather=HUMILIS_WEATHER,
            end_fraction=0.5,
        )
        self.assertTrue(numpy.all(numpy.isfinite(blended_weather.atmosphere.total_water_kg_per_kg)))
        numpy.testing.assert_allclose(
            blended_weather.forcing.average_wind_m_per_s,
            0.5 * (dry_weather.forcing.average_wind_m_per_s + HUMILIS_WEATHER.forcing.average_wind_m_per_s),
        )


class TestChangingWeather(unittest.TestCase):

    def test_air_arrives_with_the_weather(
        self,
    ) -> None:
        changing_weather = ChangingWeather(
            condition_types.CUMULUS_HUMILIS,
            domain=DOMAIN,
            weather_pattern=WEATHER_PATTERN,
        )
        start_atmosphere = changing_weather.weather.atmosphere
        flow_fields = prepare_air.generate_perturbed_air(
            condition_types.CUMULUS_HUMILIS,
            atmosphere=start_atmosphere,
        )
        initial_perturbations_k = (
            flow_fields.liquid_potential_temperature_k - start_atmosphere.potential_temperature_k
        )
        changing_weather.request_conditions(condition_types.CUMULUS_CONGESTUS, sim_time_s=0.0)
        self.assertEqual(changing_weather.cloud_conditions, condition_types.CUMULUS_CONGESTUS)
        for sim_time_s in (0.0, 200.0, 400.0, 600.0):
            flow_fields = changing_weather.advance(
                dataclasses.replace(
                    flow_fields,
                    sim_time_s=sim_time_s,
                ),
            )
            self.assertEqual(changing_weather.is_changing, sim_time_s < 600.0)
        end_atmosphere = prepare_air.generate_atmosphere(condition_types.CUMULUS_CONGESTUS, domain=DOMAIN)
        numpy.testing.assert_allclose(
            changing_weather.weather.atmosphere.potential_temperature_k,
            end_atmosphere.potential_temperature_k,
        )
        ## what sets clouds apart from the air around them is left alone
        numpy.testing.assert_allclose(
            flow_fields.liquid_potential_temperature_k - end_atmosphere.potential_temperature_k,
            initial_perturbations_k,
            atol=1e-3,
        )
        self.assertEqual(flow_fields.liquid_potential_temperature_k.dtype, numpy.float32)
        self.assertEqual(flow_fields.total_water_kg_per_kg.dtype, numpy.float32)

    def test_new_request_starts_from_where_the_weather_is(
        self,
    ) -> None:
        changing_weather = ChangingWeather(
            condition_types.CUMULUS_HUMILIS,
            domain=DOMAIN,
            weather_pattern=WEATHER_PATTERN,
        )
        flow_fields = prepare_air.generate_perturbed_air(
            condition_types.CUMULUS_HUMILIS,
            atmosphere=changing_weather.weather.atmosphere,
        )
        changing_weather.request_conditions(condition_types.CUMULUS_CONGESTUS, sim_time_s=0.0)
        flow_fields = changing_weather.advance(
            dataclasses.replace(
                flow_fields,
                sim_time_s=300.0,
            ),
        )
        potential_temperature_k = changing_weather.weather.atmosphere.potential_temperature_k
        changing_weather.request_conditions(condition_types.CUMULUS_MEDIOCRIS, sim_time_s=300.0)
        changing_weather.advance(flow_fields)
        numpy.testing.assert_allclose(
            changing_weather.weather.atmosphere.potential_temperature_k,
            potential_temperature_k,
        )

    def test_same_seed_gives_same_weather(
        self,
    ) -> None:
        choices = list_random_choices(WEATHER_PATTERN)
        ## a change every 30 minutes, after 20 minutes at the start
        self.assertEqual(len(choices), 6)
        self.assertEqual(choices, list_random_choices(WEATHER_PATTERN))
        self.assertNotEqual(
            choices,
            list_random_choices(
                dataclasses.replace(
                    WEATHER_PATTERN,
                    seed=4,
                ),
            ),
        )

    def test_request_stops_random_changes(
        self,
    ) -> None:
        changing_weather = ChangingWeather(
            condition_types.CUMULUS_MEDIOCRIS,
            domain=DOMAIN,
            weather_pattern=WEATHER_PATTERN,
        )
        changing_weather.request_random_weather(sim_time_s=0.0)
        self.assertNotEqual(changing_weather.cloud_conditions, condition_types.CUMULUS_MEDIOCRIS)
        changing_weather.request_conditions(condition_types.CUMULUS_MEDIOCRIS, sim_time_s=0.0)
        flow_fields = prepare_air.generate_perturbed_air(
            condition_types.CUMULUS_MEDIOCRIS,
            atmosphere=changing_weather.weather.atmosphere,
        )
        for sim_time_s in (600.0, 6000.0, 60_000.0):
            flow_fields = changing_weather.advance(
                dataclasses.replace(
                    flow_fields,
                    sim_time_s=sim_time_s,
                ),
            )
            self.assertEqual(changing_weather.cloud_conditions, condition_types.CUMULUS_MEDIOCRIS)
            self.assertFalse(changing_weather.is_changing)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
