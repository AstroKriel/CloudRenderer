## { SCRIPT
"""
Let a warm, moist bubble rise in two dimensions, and save pictures of its water as cloud forms.

Run it with `uv run scripts/grow_flat_cloud.py`. It takes about ten seconds.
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
from cloud_renderer import condense_water, make_atmospheres, move_air, start_bubbles

##
## === GLOBAL PARAMS
##

CELL_WIDTH: float = 25.0
NUM_CELLS_X: int = 256
NUM_CELLS_Z: int = 120
PICTURE_TIMES: tuple[float, ...] = (300.0, 600.0, 900.0, 1200.0)
FIGURE_PATH: Path = Path(__file__).parent.parent / "figures" / "flat_cloud.png"

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("letting a warm bubble rise")
    atmosphere = make_atmospheres.make_atmosphere(
        make_atmospheres.FAIR_WEATHER,
        num_cells_z=NUM_CELLS_Z,
        cell_width=CELL_WIDTH,
    )
    state = start_bubbles.start_bubble(
        start_bubbles.Bubble(
            center_height=500.0,
            radius=450.0,
            extra_theta=1.0,
            extra_water=1.5e-3,
        ),
        atmosphere=atmosphere,
        num_cells_x=NUM_CELLS_X,
        num_cells_y=1,
    )
    fig, axs = mpl_plot.subplots(
        nrows=2,
        ncols=len(PICTURE_TIMES),
        figsize=(4 * len(PICTURE_TIMES), 5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    extent = (0.0, NUM_CELLS_X * CELL_WIDTH / 1000.0, 0.0, NUM_CELLS_Z * CELL_WIDTH / 1000.0)
    for time_index, picture_time in enumerate(PICTURE_TIMES):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=picture_time,
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        )
        for row_index, water in enumerate((state.total_water, cloud_water)):
            image = axs[row_index, time_index].imshow(
                1000.0 * water[:, 0].T,
                origin="lower",
                extent=extent,
                cmap=("viridis", "Blues_r")[row_index],
                vmin=0.0,
                vmax=(17.0, 4.0)[row_index],
            )
            if time_index == len(PICTURE_TIMES) - 1:
                fig.colorbar(
                    image,
                    ax=axs[row_index, :],
                    label=("all water (g/kg)", "liquid water (g/kg)")[row_index],
                )
        axs[0, time_index].set_title(f"{picture_time / 60.0:.0f} minutes")
        axs[1, time_index].set_xlabel("x (km)")
    for row_index in range(2):
        axs[row_index, 0].set_ylabel("height (km)")
    FIGURE_PATH.parent.mkdir(exist_ok=True)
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
