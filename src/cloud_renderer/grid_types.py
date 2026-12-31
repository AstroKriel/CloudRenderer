## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any, TypeAlias

## third-party
import numpy

from numpy.typing import NDArray

##
## === TYPE ALIASES
##

## a grid of the simulation; it may hold 32-bit or 64-bit numbers, and what is computed from it holds the same kind
AirArray: TypeAlias = NDArray[numpy.floating[Any]]

## } MODULE
