## { SCRIPT
"""
Show why clouds grow: simulate a tower, and save a figure of the relative temperature, the cloud water, and the upward velocity on a vertical slice through its middle.

Condensation releases latent heat, the warmer air is buoyant and rises, and rising air cools as it expands, so that more of its vapour condenses. The relative temperature is the difference from the surrounding air at the same height, and the cloud water is the mass of droplets and ice per mass of moist air.

Run it with `uv run demos/demo_cloud_physics.py`; the figure is saved next to it. It takes about half a minute. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes a few minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from heimdall.bounds_types import IncreasingBounds, StrictlyIncreasingBounds
from huginn import manage_log
from saga import (
    add_color,
    box_positions,
    manage_figure,
    plot_data,
)

## local
from cloud_renderer import (
    condense_water,
    condition_types,
    move_air,
    prepare_air,
)
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

## finer cells, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
CLOUD_CONDITIONS: condition_types.CloudConditions = condition_types.CUMULUS_CONGESTUS
DOMAIN: Domain = Domain(
    extents_m=(3600.0, 3600.0, 7200.0),
    num_cells=(120, 120, 240) if SAVE_TO_GALLERY else (60, 60, 120),
)
NUM_MINUTES: int = 9
MAX_HEIGHT_KM: float = 5.0
## the edge of the cloud, in g of water per kg of air
EDGE_WATER_G_PER_KG: float = 0.01
## the slice, in km
SLICE_AXES: plot_data.ArrayAxes = plot_data.ArrayAxes(
    data_format="xy",
    axis0_bounds=StrictlyIncreasingBounds(-0.5e-3 * DOMAIN.extents_m[0], 0.5e-3 * DOMAIN.extents_m[0]),
    axis1_bounds=StrictlyIncreasingBounds(0.0, 1e-3 * DOMAIN.extents_m[2]),
)
## half the gap between the panels
COLORBAR_GAP_PT: float = 5.0
BOTH_SIGNS: add_color.PaletteConfig = add_color.DivergingPaletteConfig()
WATER: add_color.PaletteConfig = add_color.SequentialPaletteConfig(palette_name="Blues")

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"simulating cloud: cumulus congestus ({NUM_MINUTES} minutes, simulation time)")
    atmosphere = prepare_air.generate_atmosphere(CLOUD_CONDITIONS, domain=DOMAIN)
    flow_fields = prepare_air.generate_bubble_in_wind(CLOUD_CONDITIONS, atmosphere=atmosphere)
    with manage_log.show_progress(
        "simulating",
        total=NUM_MINUTES,
        unit="minutes (simulation time)",
    ) as progress_bar:
        for minute in range(1, NUM_MINUTES + 1):
            flow_fields = move_air.advance_until(
                flow_fields,
                atmosphere=atmosphere,
                end_time_s=60.0 * minute,
            )
            progress_bar.update(minute)
    manage_log.log_outcome("simulated cloud: cumulus congestus", status=manage_log.OutcomeStatus.SUCCESS)
    cloud_water_kg_per_kg = condense_water.compute_cloud_water(
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
        atmosphere=atmosphere,
    )
    ## the slice through the middle
    index_y = DOMAIN.num_cells[1] // 2
    temperatures_k = numpy.vectorize(condense_water.compute_temperature)(
        flow_fields.liquid_potential_temperature_k[:, index_y] * atmosphere.temperature_ratio,
        cloud_water_kg_per_kg[:, index_y],
    )
    relative_temperatures_k = temperatures_k - atmosphere.potential_temperature_k * atmosphere.temperature_ratio
    cloud_water_g_per_kg = 1000.0 * cloud_water_kg_per_kg[:, index_y]
    upward_velocities_m_per_s = flow_fields.velocity_m_per_s.z_faces[:, index_y, :-1]
    quantities = (
        ("relative temperature\n(K)", relative_temperatures_k, BOTH_SIGNS, IncreasingBounds(-4.0, 4.0)),
        ("cloud water\n(g/kg)", cloud_water_g_per_kg, WATER, IncreasingBounds(0.0, 4.0)),
        ("upward velocity\n(m/s)", upward_velocities_m_per_s, BOTH_SIGNS, IncreasingBounds(-15.0, 15.0)),
    )
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_cols=len(quantities),
        panel_aspect_ratio=1e-3 * DOMAIN.extents_m[0] / MAX_HEIGHT_KM,
        share_y_axis=True,
    )
    for panel, (label, values, palette_config, value_bounds) in zip(panel_grid[0], quantities, strict=True):
        palette = plot_data.plot_2d_array(
            panel=panel,
            array_2d=values,
            array_axes=SLICE_AXES,
            colorbar_bounds=value_bounds,
            palette_config=palette_config,
            add_colorbar=False,
        )
        add_color.add_colorbar(
            panels=panel,
            palette=palette,
            label=label,
            colorbar_side=box_positions.Positions.Side.Top,
            colorbar_gap_pt=COLORBAR_GAP_PT,
        )
        plot_data.plot_2d_contours(
            panel=panel,
            array_2d=cloud_water_g_per_kg,
            array_axes=SLICE_AXES,
            levels=numpy.array([EDGE_WATER_G_PER_KG]),
            color="black",
        )
        panel.set_xlabel("x (km)")
        panel.set_ylim(0.0, MAX_HEIGHT_KM)
    panel_grid[0, 0].set_ylabel("height (km)")
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=OUTPUT_DIR / "cloud_physics.png",
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
