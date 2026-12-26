# CloudRenderer (`cloud_renderer`)

This project grows clouds and renders them, to learn how light and air behave inside one. It is a hobby project, not a weather forecast.

The camera, the window, and saving pictures come from [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer).

## Getting set up

```bash
uv sync
```

Open a window on a cumulus made from noise; drag to rotate, scroll to zoom, and press escape to stop:

```bash
uv run scripts/view_cloud.py
```

Run the unit tests:

```bash
uv run pytest
```

## How it works

- `make_noise_clouds.py` heaps up balls on a flat base, and lets noise that looks like packed billows eat into them.
- `prepare_grids.py` works out how much sunlight reaches each cell, and how far a ray can jump through clear air.
- `marched_cloud.py` lets light scatter once on its way to you. It is quick, but the cloud is almost black.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
