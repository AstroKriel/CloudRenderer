## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

from collections.abc import Callable
from typing import Any

## third-party
import numpy

## local
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.condition_types import CirrusLayer, CloudConditions
from cloud_renderer.generate_bubbles import Bubble
from cloud_renderer.generate_landscapes import Landscape
from cloud_renderer.generate_noise_clouds import CumulusShape
from cloud_renderer.heat_ground import GroundType, LandscapeHeating
from cloud_renderer.show_grown_clouds import CloudAppearance
from cloud_renderer.show_rolling_scenes import RollingSceneAppearance

##
## === GLOBAL PARAMS
##

GOOD_BUBBLE: dict[str, float] = {
    "center_height_m": 450.0,
    "radius_m": 550.0,
    "excess_potential_temperature_k": 0.8,
    "excess_water_kg_per_kg": 1.2e-3,
}
GOOD_FORCING: dict[str, Any] = {
    "ground_heating_w_per_m2": 120.0,
    "ground_evaporation_w_per_m2": 350.0,
    "relaxation_time_s": 3600.0,
    "average_wind_m_per_s": numpy.zeros(4),
}
## what to make, the other values it needs, the input to get wrong, and wrong values for it
BAD_VALUES: tuple[tuple[Callable[..., object], dict[str, Any], str, tuple[object, ...]], ...] = (
    (CloudConditions, {}, "surface_potential_temperature_k", (0.0, -5.0, math.nan)),
    (CloudConditions, {}, "surface_water_kg_per_kg", (-1e-3, 1.0)),
    (CloudConditions, {}, "potential_temperature_gradient_k_per_m", (0.0, math.inf)),
    (CloudConditions, {}, "relative_humidity", (-0.1, 1.0)),
    (CloudConditions, {}, "relaxation_time_s", (0.0, )),
    (CloudConditions, {}, "wind_shear_per_s", (math.nan, )),
    (CirrusLayer, {}, "relative_humidity", (-0.1, 1.6)),
    (CirrusLayer, {}, "humidity_perturbation_fraction", (-0.1, )),
    (Bubble, GOOD_BUBBLE, "radius_m", (0.0, -1.0)),
    (Bubble, GOOD_BUBBLE, "perturbation_fraction", (-0.1, )),
    (Forcing, GOOD_FORCING, "ground_heating_w_per_m2", (math.nan, numpy.array([[1.0, math.inf]]))),
    (Forcing, GOOD_FORCING, "average_wind_m_per_s", (numpy.array([math.nan]), )),
    (
        GroundType,
        {
            "relative_energy": 1.0,
        },
        "bowen_ratio",
        (-1.0, ),
    ),
    (
        LandscapeHeating,
        {
            "landscape": Landscape(),
        },
        "contrast",
        (-0.1, 1.1),
    ),
    (Landscape, {}, "forest_fraction", (-0.1, 1.1)),
    (CumulusShape, {}, "num_puffs", (0, )),
    (Lighting, {}, "light_elevation_rad", (90.0, )),
    (Lighting, {}, "light_color", ((1.0, 1.0), (1.0, -1.0, 1.0))),
    (CloudAppearance, {}, "droplet_radius_m", (0.0, math.inf)),
    (RollingSceneAppearance, {}, "end_fade_width_m", (0.0, )),
)

##
## === TEST SUITE
##


class TestInputChecks(unittest.TestCase):

    def test_bad_values_are_rejected_by_name(
        self,
    ) -> None:
        for make_fn, good_params, param_name, values in BAD_VALUES:
            for value in values:
                with self.subTest(
                        param_name=param_name,
                        value=value,
                ), self.assertRaisesRegex(
                        ValueError,
                        f"`{param_name}",
                ):
                    make_fn(**{**good_params, param_name: value})

    def test_wrong_types_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(TypeError, "`relative_humidity`"):
            CloudConditions(relative_humidity="damp")  # pyright: ignore[reportArgumentType]
        with self.assertRaisesRegex(TypeError, "`num_puffs`"):
            CumulusShape(num_puffs=2.5)  # pyright: ignore[reportArgumentType]


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
