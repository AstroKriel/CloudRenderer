# CloudRenderer (`cloud_renderer`)

This project grows clouds and renders them, to learn how light and air behave inside one. It is a hobby project, not a weather forecast.

The camera, the window, and saving pictures come from [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer).

## Getting set up

```bash
uv sync
```

Grow a type of cloud (`small_puffs`, `heaps`, or `towers`), then look at it after 12 minutes:

```bash
uv run scripts/grow_cloud.py towers  # takes a few minutes
uv run scripts/view_grown_cloud.py datasets/towers_12min.npz
```

Open a window on a cumulus made from noise; drag to rotate, scroll to zoom, and press escape to stop:

```bash
uv run scripts/view_cloud.py
```

Save pictures of it to `figures/`:

```bash
uv run scripts/render_cloud.py
```

Open a window on clouds that keep forming and vanishing by themselves; to change the weather, edit `CONDITIONS` in the script:

```bash
uv run scripts/view_live_clouds.py
```

Let a warm bubble rise in two dimensions, and save how its water moves and condenses:

```bash
uv run scripts/grow_flat_cloud.py
```

Run the unit tests:

```bash
uv run pytest
```

Compare with exact answers, and save plots to `figures/`:

```bash
uv run vtests/test_layer_transmission.py  # light through a thick layer
uv run vtests/test_steady_vortices.py  # air that should not change
uv run vtests/test_gravity_waves.py  # air that bobs up and down
```

## Types of cloud

A type is an instance of `CloudConditions`, which holds the physical conditions that a cloud grows in. To change one condition, copy a type:

```python
leaning_towers = dataclasses.replace(cloud_conditions.TOWERS, wind_shear=0.004)
```

What changes only the picture, such as the size of the droplets or the place of the sun, is in `CloudAppearance`. Trying other values of those needs no new simulation.

## How it works

Light:

- `make_noise_clouds.py` heaps up balls on a flat base, and lets noise that looks like packed billows eat into them.
- `prepare_grids.py` works out how much sunlight reaches each cell, and how far a ray can jump through clear air.
- `marched_cloud.py` lets light scatter once on its way to you. It is quick, but the cloud is almost black. It can also imitate light that scatters many times, and light from the sky, which is what the live window uses.
- `traced_cloud.py` follows random paths that scatter as often as they like, which makes the cloud white. Each picture is noisy, so many are averaged.

Air:

- `cloud_conditions.py` holds the types of cloud, and turns their conditions into air.
- `make_atmospheres.py` works out the still air that a cloud grows in, from temperature and moisture at a few heights.
- `start_bubbles.py` puts a warm, moist bubble in it.
- `condense_water.py` works out how much water is liquid, and how strongly each cell is lifted.
- `carry_fields.py` moves heat, water, and momentum from cell to cell, without losing any.
- `remove_divergence.py` finds the pressure that stops air from piling up.
- `move_air.py` puts these together into a time step.
- `drive_air.py` warms and moistens the air from the ground, and slowly pulls it back to the weather it started with, so that clouds keep forming.
- `show_grown_clouds.py` turns liquid water into something that scatters light.
- `grow_in_background.py` keeps the air moving in another process, so that the window never waits for it.

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
