## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## personal
from heimdall import validate_types

## local
from cloud_renderer.generate_bubbles import Bubble

##
## === DATA TYPES
##


@dataclass(frozen=True)
class CirrusLayer:
    """
    Moist air high up, such as drifts in ahead of a front, where thin clouds of ice (cirrus) can form.

    Fields
    ---
    - `bottom_height_m`, `top_height_m`:
        In m.

    - `relative_humidity`:
        The average relative humidity next to ice, where 1 is just enough for cloud. The air is uneven, so some of it makes cloud below 1 as well.

    - `humidity_perturbation_fraction`:
        By which part of itself the water typically differs from place to place at the start.

    - `potential_temperature_gradient_k_per_m`:
        How quickly potential temperature rises with height, in K/m. Clouds need a small value to turn over.

    - `wind_shear_per_s`:
        How much faster the wind along x blows for each metre of height, in 1/s, from `SHEAR_ROOM_M` below the layer up to its top. It pulls falling ice into streaks.
    """

    bottom_height_m: float = 9600.0
    top_height_m: float = 10_600.0
    relative_humidity: float = 1.02
    humidity_perturbation_fraction: float = 0.08
    potential_temperature_gradient_k_per_m: float = 1.0e-3
    wind_shear_per_s: float = 3.0e-3

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "bottom_height_m",
                "top_height_m",
                "potential_temperature_gradient_k_per_m",
                "wind_shear_per_s",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
            )
        validate_types.ensure_finite_scalar(
            param=self.humidity_perturbation_fraction,
            param_name="humidity_perturbation_fraction",
            require_positive=True,
            allow_zero=True,
        )
        validate_types.ensure_in_bounds(
            param=self.relative_humidity,
            param_name="relative_humidity",
            min_value=0.0,
            max_value=1.5,
        )
        if not 0.0 < self.bottom_height_m < self.top_height_m:
            raise ValueError(
                "`bottom_height_m` must be above 0 and below `top_height_m`;"
                f" got {self.bottom_height_m} and {self.top_height_m}.",
            )


@dataclass(frozen=True)
class CloudConditions:
    """
    The physical conditions that a cloud grows in; what kind of cloud appears follows from them.

    From the ground up, the air has a mixed layer, a layer that clouds grow through, and the stratosphere, where it stops getting colder. Nothing else stops a cloud: it rises for as long as it is warmer than the air around it. To change one condition of a type below, use `dataclasses.replace(CUMULUS_CONGESTUS, wind_shear_per_s=0.004)`.

    Fields
    ---
    - `surface_potential_temperature_k`, `surface_water_kg_per_kg`:
        Potential temperature in K and vapour in kg per kg of air, both the same throughout the mixed layer. Together they set the height of the cloud base.

    - `mixed_layer_depth_m`:
        How deep the layer that the sun has stirred is, in m.

    - `potential_temperature_gradient_k_per_m`:
        How quickly potential temperature rises with height above the mixed layer, in K/m. This is the stability of the air. Condensing warms rising cloud by just under 0.006 K/m, and by less where dry air mixes in. With a much smaller gradient, the cloud stays warmer than its surroundings and shoots up; with a larger one, it soon stops.

    - `relative_humidity`:
        The relative humidity from the mixed layer to the tropopause, from 0 to 1, next to droplets or ice, whichever the cold allows. Dry air evaporates the edges of a cloud as it mixes in.

    - `tropopause_height_m`:
        Where it stops getting colder with height, in m; the stratosphere begins there. On Earth it is 8 to 18 km up, and only the strongest storms reach it.

    - `cirrus_layer`:
        Moist air high up, which makes thin clouds of ice; `None` leaves them out.

    - `wind_shear_per_s`:
        How much faster the wind along x blows for each metre of height, in 1/s. The view moves with the average wind.

    - `surface_pressure_pa`:
        In Pa.

    - `ground_heating_w_per_m2`, `ground_evaporation_w_per_m2`, `relaxation_time_s`:
        What heats, moistens, and relaxes the air, in W/m^2, W/m^2, and s; see `Forcing`.

    - `bubble`:
        The warm air that sets off a single cloud.
    """

    surface_potential_temperature_k: float = 299.0
    surface_water_kg_per_kg: float = 15.5e-3
    mixed_layer_depth_m: float = 700.0
    potential_temperature_gradient_k_per_m: float = 4.5e-3
    relative_humidity: float = 0.8
    tropopause_height_m: float = 11_000.0
    cirrus_layer: CirrusLayer | None = CirrusLayer()
    wind_shear_per_s: float = 0.0
    surface_pressure_pa: float = 101_500.0
    ground_heating_w_per_m2: float = 120.0
    ground_evaporation_w_per_m2: float = 350.0
    relaxation_time_s: float = 3600.0
    bubble: Bubble = Bubble(
        center_height_m=450.0,
        radius_m=550.0,
        excess_potential_temperature_k=0.8,
        excess_water_kg_per_kg=1.2e-3,
        perturbation_fraction=0.4,
    )

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "surface_potential_temperature_k",
                "mixed_layer_depth_m",
                "potential_temperature_gradient_k_per_m",
                "tropopause_height_m",
                "surface_pressure_pa",
                "relaxation_time_s",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )
        for param_name in (
                "wind_shear_per_s",
                "ground_heating_w_per_m2",
                "ground_evaporation_w_per_m2",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
            )
        validate_types.ensure_in_bounds(
            param=self.surface_water_kg_per_kg,
            param_name="surface_water_kg_per_kg",
            min_value=0.0,
            max_value=1.0,
            include_max=False,
        )
        validate_types.ensure_in_bounds(
            param=self.relative_humidity,
            param_name="relative_humidity",
            min_value=0.0,
            max_value=1.0,
            include_max=False,
        )
        if self.mixed_layer_depth_m >= self.tropopause_height_m:
            raise ValueError(
                "`mixed_layer_depth_m` must be below `tropopause_height_m`;"
                f" got {self.mixed_layer_depth_m} and {self.tropopause_height_m}.",
            )


##
## === TYPES OF CLOUD
##

## these differ in how stable the air is; the values are chosen to look typical, not taken from soundings
CUMULUS_HUMILIS: CloudConditions = CloudConditions(  # small, low puffs
    potential_temperature_gradient_k_per_m=6.5e-3,
)
CUMULUS_MEDIOCRIS: CloudConditions = CloudConditions(  # medium puffs
    potential_temperature_gradient_k_per_m=4.5e-3,
)
## these clouds pump up so much water that they need drier air around them, or they soon cover the whole sky
CUMULUS_CONGESTUS: CloudConditions = CloudConditions(  # towers
    potential_temperature_gradient_k_per_m=3.0e-3,
    relative_humidity=0.6,
)

CLOUD_TYPES: dict[str, CloudConditions] = {
    "cumulus_humilis": CUMULUS_HUMILIS,
    "cumulus_mediocris": CUMULUS_MEDIOCRIS,
    "cumulus_congestus": CUMULUS_CONGESTUS,
}

## } MODULE
