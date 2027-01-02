"""napari-ndev: No-code bioimage analysis toolkit for napari.

This package provides widgets for bioimage analysis workflows in napari.
Widgets are discovered via the napari plugin system (napari.yaml).

For programmatic use, the following module is available:
- morphology: Functions for label morphology operations

For measuring labels, use ndev-measure:
    from ndev_measure import measure

For reading and writing images, use ndevio:
    from ndevio import nImage
    from ndevio.widgets._utilities_container import UtilitiesContainer

Settings for reading and exporting are ndevio's, in napari's preferences
(napari 0.9 or newer).

Modules are lazily imported to minimize startup time.
"""

import importlib
from typing import TYPE_CHECKING

try:
    from napari_ndev._version import version as __version__
except ImportError:
    __version__ = 'unknown'


__all__ = [
    '__version__',
    'morphology',
]


def __getattr__(name: str):
    """Lazily import modules to speed up package import."""
    if name == 'morphology':
        module = importlib.import_module(f'.{name}', __name__)
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


if TYPE_CHECKING:
    from napari_ndev import morphology
