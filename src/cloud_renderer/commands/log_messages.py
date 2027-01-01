## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Iterable, Mapping

## personal
from hlidskjalf.views import window_controls
from huginn import manage_log

## local
from cloud_renderer.domain_types import Distortion

##
## === MESSAGES
##


def log_controls(
    weather_by_key: Mapping[str, str] | None = None,
) -> None:
    """List what the mouse and keys do in a window, and that it starts out black; not every window has weather to change."""
    manage_log.log_note("controls", items=window_controls.describe_controls(weather_by_key))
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
