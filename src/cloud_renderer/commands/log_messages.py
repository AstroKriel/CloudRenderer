## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Iterable, Mapping

## personal
from huginn import manage_log

## local
from cloud_renderer.domain_types import Distortion

##
## === GLOBAL PARAMS
##

VIEW_CONTROLS: dict[str, str] = {
    "drag": "rotate",
    "right drag, arrow keys": "pan",
    "scroll": "zoom",
    "R": "back to the first view",
}

##
## === MESSAGES
##


def log_controls(
    weather_by_key: Mapping[str, str] | None = None,
) -> None:
    """List what the mouse and keys do in a window, and that it starts out black; not every window has weather to change."""
    if weather_by_key is None:
        weather_by_key = {}
    manage_log.log_note(
        "controls",
        items={
            **VIEW_CONTROLS,
            **weather_by_key,
            "escape": "stop",
        },
    )
    manage_log.log_note("window is black while the rendering code compiles")


def log_distortions(
    distortions: Iterable[Distortion],
) -> None:
    for distortion in distortions:
        manage_log.log_outcome(
            distortion.problem,
            status=manage_log.OutcomeStatus.WARNING,
            items={
                "effect": distortion.effect,
                "fix": distortion.fix,
            },
        )


## } MODULE
