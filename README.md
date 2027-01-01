# CloudRenderer

Clouds form where warm, moist air rises and cools until its water condenses, and they look white because light scatters many times between their droplets. This project simulates both, so that the kind of cloud follows from the physical conditions it grows in. It is made for learning about cloud dynamics and ray tracing, and is not a weather forecast.

The same cloud, path traced with more and more scatterings (top), and approximated in far less time with summed octaves (bottom):

<p align="center">
  <img src="./gallery/rendered_noise.png" width="100%" alt="One cloud, path traced with up to 1, 10, and 100 scatterings, and rendered with 1, 4, and 16 summed octaves">
</p>

A slice through a tower, where condensing water warms the air and makes it rise:

<p align="center">
  <img src="./gallery/cloud_physics.png" width="80%" alt="The relative temperature, cloud water, and upward velocity inside a tower of cloud">
</p>

A landscape and its clouds, rolling past:

<p align="center">
  <img src="./gallery/rolling_scene.gif" width="80%" alt="Clouds forming and vanishing above a landscape that rolls past">
</p>

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/CloudRenderer.git
cd CloudRenderer
uv sync
```

> **Note:** if a run stops with `ModuleNotFoundError: No module named 'cloud_renderer.<module>'` after a `git pull`, run `./clear_numba_cache.sh`, which clears the functions that were compiled for the older version.

---

## Quick start

### Watching clouds form

```bash
uv run cloud_renderer view-scene --cloud-type cumulus_humilis
```

Clouds form and vanish for as long as the window is open, and the terminal lists what the mouse and keys do. The cloud types are `cumulus_humilis` (small, low puffs), `cumulus_mediocris` (medium puffs), and `cumulus_congestus` (towers, the default).

To watch them roll past above a landscape that never repeats, use `view-rolling-scene`, which takes the same options.

### Changing the weather

```bash
uv run cloud_renderer view-scene --changing-weather
```

This keeps changing to another type of cloud at random. You can also press a number key at any time: 1, 2, and 3 change to the cloud types in the order above and stay there, and 0 changes at random from then on.

### Matching the detail to your computer

```bash
uv run cloud_renderer view-scene \
    --region-width-m 3200 \
    --cell-width-m 50 \
    --show-performance
```

Smaller cells show more detail, and a wider region shows more clouds, but both take longer to simulate. `--show-performance` shows whether your computer keeps up, and saves the measurements every second in `performance/`, with one `.csv` file per run. `--playback-multiple` fast forwards. The region must be a whole number of cells wide.

### Simulating a single cloud

```bash
uv run cloud_renderer simulate-cloud --cloud-type cumulus_congestus
```

This shows how a cloud forms, from a bubble of warm air to a full cloud. It takes a few minutes, and saves the cloud once per simulated minute in `datasets/simulated_cloud/`, wherever you run it from, with a folder for each choice:

```text
datasets/simulated_cloud/cloud_type=cumulus_congestus/extents_m=3520x3520x12000/num_cells=88x88x300/cloud-minute=18.npz
```

To look at a saved cloud:

```bash
uv run cloud_renderer view-cloud --file-path <path/to/cloud>.npz
```

### Making your own cloud type

A cloud type sets the physical conditions of the air, such as its humidity, stability, and wind shear. Start from an existing one in `src/cloud_renderer/condition_types.py`, and add yours to `CLOUD_TYPES` there; every command will then accept its name:

```python
import dataclasses

LEANING_CUMULUS_CONGESTUS: CloudConditions = dataclasses.replace(CUMULUS_CONGESTUS, wind_shear_per_s=0.004)
```

The other settings, such as the size of the region and the look of the clouds, are at the top of the commands in `src/cloud_renderer/commands/`.

### Running the demos

Each demo makes one of the figures above, and saves it in `demos/`:

| Demo | What it shows | Time |
|---|---|---|
| `uv run demos/demo_rendered_noise.py` | why clouds are white | half a minute |
| `uv run demos/demo_cloud_physics.py` | why clouds grow | half a minute |
| `uv run demos/demo_rolling_scene.py` | clouds and a landscape rolling past | several minutes |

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

## References

- Alduchov, O. A. & Eskridge, R. E. (1996), J. Appl. Meteorol. 35, 601, doi:10.1175/1520-0450(1996)035<0601:IMFAOS>2.0.CO;2: how much vapour air holds next to ice.
- Bolton, D. (1980), Mon. Weather Rev. 108, 1046, doi:10.1175/1520-0493(1980)108<1046:TCOEPT>2.0.CO;2: how much vapour air holds next to liquid water.
- Colella, P. & Woodward, P. R. (1984), J. Comput. Phys. 54, 174, doi:10.1016/0021-9991(84)90143-8: the parabolas in `shift_layers`.
- Deng, M. et al. (2024), Agric. For. Meteorol. 356, 110186, doi:10.1016/j.agrformet.2024.110186: how dry ground shares heat and moisture, which stands in for rock in `heat_ground`.
- Duff, T. et al. (2017), JCGT 6, 1, https://jcgt.org/published/0006/01/01/: the directions at right angles to a ray in `sample_directions`.
- Felzenszwalb, P. F. & Huttenlocher, D. P. (2012), Theory Comput. 8, 415, doi:10.4086/toc.2012.v008a019: measuring the clear air around a cloud, in `measure_distances`.
- Henyey, L. G. & Greenstein, J. L. (1941), ApJ 93, 70, doi:10.1086/144246: how droplets spread light, in `compute_phase_functions`.
- Heymsfield, A. J. & Donner, L. J. (1990), J. Atmos. Sci. 47, 1865, doi:10.1175/1520-0469(1990)047<1865:ASFPIC>2.0.CO;2: how fast ice crystals fall.
- Klemp, J. B. & Wilhelmson, R. B. (1978), J. Atmos. Sci. 35, 1070, doi:10.1175/1520-0469(1978)035<1070:TSOTDC>2.0.CO;2: how cloud turns into rain, and how rain falls and evaporates, in `drop_rain`.
- Masset, F. (2000), A&AS 141, 165, doi:10.1051/aas:2000116: moving each layer of air with its average wind.
- Taylor, G. I. & Green, A. E. (1937), Proc. R. Soc. Lond. A 158, 499, doi:10.1098/rspa.1937.0036: the steady vortices in `vtests/`.
- Wilson, K. B. et al. (2002), Water Resour. Res. 38(12), doi:10.1029/2001WR000989: how grass and forest share heat and moisture, in `heat_ground`.
- Woodcock, E. R. et al. (1965), Argonne National Laboratory report ANL-7050, 557: finding the next droplet along a path in `traced_cloud`.
- Woolway, R. I. et al. (2018), Limnol. Oceanogr. 63, 2436, doi:10.1002/lno.10950: how lakes share heat and moisture, in `heat_ground`.
- Worley, S. (1996), Proc. SIGGRAPH '96, 291, doi:10.1145/237170.237267: `generate_worley_noise` in `generate_noise_clouds`.
- Wrenninge, M., Kulla, C. & Lundqvist, V. (2013), ACM SIGGRAPH 2013 Talks, doi:10.1145/2504459.2504518: the summed octaves in `marched_cloud`, which approximate light that scatters many times.

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
