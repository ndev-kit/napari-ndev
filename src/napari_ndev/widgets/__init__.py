"""
Widget containers for the napari-ndev package.

The available containers include:
- nDevContainer: Main application container. It gathers the widgets of
  ndevio, ndev-apoc, ndev-workflows, ndev-measure and ndev-settings.

Settings are managed by the ndev-settings package. The settings widget
is available via: Plugins > ndev Settings (ndev-settings)

Note: Widgets are discovered via napari.yaml and should not be imported directly.
They are loaded lazily by napari when needed.
"""
