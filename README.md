# CloudRenderer

Clouds form where warm, moist air rises and cools until its water condenses, and they look white because light scatters many times between their droplets. This project simulates both, so that the kind of cloud follows from the physical conditions it grows in. It is made for learning about cloud dynamics and ray tracing, and is not a weather forecast.

A single tower, grown from a bubble of warm, moist air:

<p align="center">
  <img src="./gallery/growing_tower.png" width="100%" alt="A tower of cloud after 6, 9, and 13 minutes">
</p>

Fifty minutes of small puffs, forming and vanishing above warm ground:

<p align="center">
  <img src="./gallery/type_small_puffs.gif" width="80%" alt="Small puffs of cloud forming and vanishing">
</p>

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/CloudRenderer.git
cd CloudRenderer
uv sync
```

---

## Quick start

### Watching clouds form

```bash
uv run cloud_renderer view-scene --cloud-type small_puffs
```

The ground keeps warming and moistening the air, so clouds form and vanish for as long as the window is open. Drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop. The cloud types are `small_puffs`, `heaps` and `towers` (the default).

### Growing a single cloud

```bash
uv run cloud_renderer grow-cloud --cloud-type towers
```

This takes a few minutes, and saves the cloud once per simulated minute in a folder inside the current one. To open a saved cloud without growing it again, use:

```bash
uv run cloud_renderer view-cloud --file-path <path/to/cloud>.npz
```

### Changing the conditions

Each cloud type is a `CloudConditions` in `src/cloud_renderer/cloud_conditions.py`, which sets properties such as the humidity, stability and wind shear of the air. Copy a type to change it, and add the copy to `CLOUD_TYPES`, so that both commands accept it:

```python
import dataclasses

LEANING_TOWERS: CloudConditions = dataclasses.replace(TOWERS, wind_shear=0.004)
```

### Units

Everything is in SI units: metres, seconds, kelvin, pascals, and watts, with angles in radians. Names therefore do not repeat the unit, and the docstring of each data class says it for every field. A name only has a unit when it is a different one, such as `NUM_MINUTES`, or when it is time on your own clock, such as `SECONDS_PER_FRAME`.

### Changing the region

A `Domain` sets how far the simulated region reaches, in metres, and how many cells it is divided into, separately along x, y and z. The live scene takes it from `PLAN` in `commands/view_scene.py`, and `grow-cloud` from `DOMAIN` in `commands/grow_cloud.py`. This one puts more detail into a smaller region, and runs about three times slower than the default:

```python
Domain(
    extents=(3200.0, 3200.0, 4000.0),
    num_cells=(64, 64, 80),
)
```

Both commands warn about a region that may distort the clouds, such as a very narrow one.

### Adding a landscape

```bash
uv run demos/demo_landscape.py
```

This lets clouds form above hills and lakes that catch their shadows, and saves a picture next to the script. The land is only there to look at: the air does not feel the hills. `LANDSCAPE` in the script sets how wide and high the hills are, and `VIEW` opens a window instead.

### Watching clouds pass by

```bash
uv run cloud_renderer view-belt --cloud-type heaps
```

Here the land and the clouds move past together, like on a conveyor belt, and the land never repeats. The air is a closed ring that is longer than the view. The part out of sight is the ghost zone, where the clouds that left change before they come back in at the other end.

About 10 minutes out of sight is enough, and the command warns when it is less. `BELT` in `commands/view_belt.py` sets the region in view, the length of the ghost zone and the speed. `demos/demo_belt.py` saves an animation of the same thing.

### Changing the picture

Properties that only affect the picture, such as the droplet radius, are in `CloudAppearance`, and changing those needs no new simulation.

---

## Running the test suite

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests, which compare with exact solutions and save plots to `figures/`:

```bash
uv run vtests/run_all.py
```

---

## Project layout

```text
CloudRenderer/
├── src/cloud_renderer/  # the air, the light, and the commands
├── demos/  # scripts that show one part at a time, and make the figures above
├── gallery/  # the figures above
├── utests/  # unit tests
└── vtests/  # validation tests
```

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
