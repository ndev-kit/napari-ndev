"""
Widget containers for the napari-ndev package.

The available containers include:
- nDevContainer: Main application container. It gathers the widgets of
  ndevio, ndev-apoc, ndev-workflows and ndev-measure.

Settings for reading and exporting are ndevio's, in napari's preferences
(napari 0.9 or newer).

Note: Widgets are discovered via napari.yaml and should not be imported directly.
They are loaded lazily by napari when needed.
"""
