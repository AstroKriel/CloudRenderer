# CloudRenderer (`cloud_renderer`)

This project grows clouds and renders them, to learn how air and light behave inside one. The ground warms and moistens the air, the air rises and cools, and clouds form and vanish by themselves. It is a hobby project, not a weather forecast.

A single tower, grown from a bubble of warm, moist air:

| 6 minutes | 9 minutes | 13 minutes |
|---|---|---|
| ![a tower after 6 minutes](./gallery/tower_06min.png) | ![after 9 minutes](./gallery/tower_09min.png) | ![after 13 minutes](./gallery/tower_13min.png) |

Fifty minutes of small puffs, which form and vanish above warm ground:

<p align="center">
  <img src="./gallery/type_small_puffs.gif" width="80%" alt="Small puffs of cloud forming and vanishing">
</p>

---

## Getting set up

```bash
uv sync
```

Then run the tool from this folder. `--help` lists the commands, and `<command> --help` lists what a command takes:

```bash
uv run cloud_renderer --help
```

| Command | What it does |
|---|---|
| `cloud_renderer view-scene [--cloud-type NAME]` | opens a window on clouds that keep forming and vanishing by themselves |
| `cloud_renderer grow-cloud [--cloud-type NAME]` | grows one cloud, which takes a few minutes, and saves it every minute in a folder inside the current one |
| `cloud_renderer view-cloud --file-path PATH` | opens a window on a saved cloud, without growing it again |

The cloud type is `small_puffs`, `heaps`, or `towers`, and is towers if you leave it out. In a window, drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop.

Everything else is set in the code. The size of the grid and of the window are at the top of each file in `commands/`, or in the call that opens the window.

The demos save their figures next to themselves, where git ignores them:

| Demo | What it shows |
|---|---|
| `demo_growing_tower.py` | one tower, at three moments of its life |
| `demo_cloud_types.py` | an animation of each type of cloud |
| `demo_light.py` | one cloud, lit by light that scatters once, by a quick imitation, and by light that scatters freely |
| `demo_flat_cloud.py` | how water moves and condenses in a warm bubble, in two dimensions |
| `demo_noise_cloud.py` | a window on a cumulus made from noise |

```bash
uv run demos/demo_growing_tower.py
uv run demos/demo_cloud_types.py
```

To renew the figures in `gallery/` after the look has changed, set `SAVE_TO_GALLERY` at the top of `demo_growing_tower.py` and `demo_cloud_types.py`, and run them again. The cells are then finer and the pictures larger.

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

---

## Types of cloud

A type is an instance of `CloudConditions`, which holds the physical conditions that a cloud grows in. To change one condition, copy a type:

```python
leaning_towers = dataclasses.replace(cloud_conditions.TOWERS, wind_shear=0.004)
```

What changes only the picture, such as the size of the droplets or the place of the light source, is in `CloudAppearance`. Trying other values of those needs no new simulation.

The colours of the sky are in `Lighting`: blue overhead, fading to almost white at the horizon. Haze hides the ground, but light from it still reaches the clouds.

---

## How it works

The camera, the window, and saving pictures come from [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer).

Light:

- `make_noise_clouds.py` heaps up balls on a flat base, and lets noise that looks like packed billows eat into them.
- `prepare_grids.py` works out how much light from the source reaches each cell, and how far a ray can jump through clear air.
- `marched_cloud.py` lets light scatter once on its way to you. It is quick, but the cloud is almost black. It can also imitate light that scatters many times, and light from the sky, which is what the live window uses.
- `traced_cloud.py` follows random paths that scatter as often as they like, which makes the cloud white. Each picture is noisy, so many are averaged.

Air:

- `cloud_conditions.py` holds the types of cloud, and turns their conditions into air.
- `make_atmospheres.py` works out the still air that a cloud grows in, from temperature and moisture at a few heights.
- `start_bubbles.py` puts a warm, moist bubble in it.
- `condense_water.py` works out how much water is liquid, and how strongly each cell is lifted.
- `carry_fields.py` moves heat, water, and momentum from cell to cell, without losing any.
- `combine_grids.py` holds the plain sums and averages between those steps, compiled so that they use every core.
- `remove_divergence.py` finds the pressure that stops air from piling up.
- `move_air.py` puts these together into a time step.
- `drive_air.py` warms and moistens the air from the ground, and slowly pulls it back to the weather it started with, so that clouds keep forming.
- `show_grown_clouds.py` turns liquid water into something that scatters light.
- `grow_in_background.py` keeps the air moving in another process, so that the window never waits for it.

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
