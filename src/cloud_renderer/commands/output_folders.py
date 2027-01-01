## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## local
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

## in the repository, wherever the command is run from; git ignores what is saved there
DATASETS_DIR: Path = Path(__file__).resolve().parents[3] / "datasets"

##
## === OUTPUT FOLDERS
##


def get_run_dir(
    *,
    run_type: str,
    cloud_type: str,
    domain: Domain,
) -> Path:
    """Get the folder for what a run saves: one for the type of run, such as `simulated_cloud`, then one level for each choice that was made."""
    extents_text = "x".join(f"{_extent_m:g}" for _extent_m in domain.extents_m)
    num_cells_text = "x".join(str(_num_cells) for _num_cells in domain.num_cells)
    return (
        DATASETS_DIR / run_type / f"cloud_type={cloud_type}" / f"extents_m={extents_text}" /
        f"num_cells={num_cells_text}"
    )


## } MODULE
