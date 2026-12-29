## { SCRIPT
"""
Let a warm, moist bubble rise in two dimensions, and save pictures of its water as cloud forms.

Run it with `uv run demos/demo_flat_cloud.py`; the picture is saved next to it. It takes about ten seconds.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot

## personal
from huginn import manage_log

## local
from cloud_renderer import (
    condense_water,
    make_atmospheres,
    move_air,
    start_bubbles,
)
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

DOMAIN: Domain = Domain(
    extents_m=(6400.0, 25.0, 3000.0),
    num_cells=(256, 1, 120),
)
PICTURE_TIMES_SECONDS: tuple[float, ...] = (300.0, 600.0, 900.0, 1200.0)
FIGURE_PATH: Path = Path(__file__).parent / "flat_cloud.png"

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("letting a warm bubble rise")
    atmosphere = make_atmospheres.make_atmosphere(
        make_atmospheres.FAIR_WEATHER,
        domain=DOMAIN,
    )
    state = start_bubbles.start_bubble(
        start_bubbles.Bubble(
            center_height_m=500.0,
            radius_m=450.0,
            extra_theta_k=1.0,
            extra_water_kg_per_kg=1.5e-3,
        ),
        atmosphere=atmosphere,
    )
    fig, axs = mpl_plot.subplots(
        nrows=2,
        ncols=len(PICTURE_TIMES_SECONDS),
        figsize=(4 * len(PICTURE_TIMES_SECONDS), 5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    extent = (0.0, DOMAIN.extents_m[0] / 1000.0, 0.0, DOMAIN.extents_m[2] / 1000.0)
    for time_index, picture_time in enumerate(PICTURE_TIMES_SECONDS):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time_seconds=picture_time,
        )
        cloud_water_kg_per_kg = condense_water.compute_cloud_water(
            liquid_theta_k=state.liquid_theta_k,
            total_water_kg_per_kg=state.total_water_kg_per_kg,
            atmosphere=atmosphere,
        )
        for row_index, water in enumerate((state.total_water_kg_per_kg, cloud_water_kg_per_kg)):
            image = axs[row_index, time_index].imshow(
                1000.0 * water[:, 0].T,
                origin="lower",
                extent=extent,
                cmap=("viridis", "Blues_r")[row_index],
                vmin=0.0,
                vmax=(17.0, 4.0)[row_index],
            )
            if time_index == len(PICTURE_TIMES_SECONDS) - 1:
                fig.colorbar(
                    image,
                    ax=axs[row_index, :],
                    label=("all water (g/kg)", "liquid water (g/kg)")[row_index],
                )
        axs[0, time_index].set_title(f"{picture_time / 60.0:.0f} minutes")
        axs[1, time_index].set_xlabel("x (km)")
    for row_index in range(2):
        axs[row_index, 0].set_ylabel("height (km)")
    fig.savefig(FIGURE_PATH, dpi=150)
    mpl_plot.close(fig)
    manage_log.log_outcome(
        f"saved {FIGURE_PATH}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
