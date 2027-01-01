# CloudRenderer

Clouds form where warm, moist air rises and cools until its water condenses, and they look white because light scatters many times between their droplets. This project simulates both, so that the kind of cloud follows from the physical conditions it grows in. It is made for learning about cloud dynamics and ray tracing, and is not a weather forecast.

Clouds are white because light scatters many times in them. Path tracing follows that light, and summed octaves approximate it in far less time (rendered on 4 cores, with 64 paths per pixel):

<p align="center">
  <img src="./gallery/rendered_noise.png" width="100%" alt="One cloud, path traced with up to 1, 10, and 100 scatterings, and rendered with 1, 4, and 16 summed octaves">
</p>

Clouds grow because condensing water warms the air, which makes it rise. This is a slice through a tower after 9 minutes, with its edge in black:

<p align="center">
  <img src="./gallery/cloud_physics.png" width="80%" alt="The relative temperature, cloud water, and upward velocity inside a tower of cloud">
</p>

A landscape and its clouds, scrolling past:

<p align="center">
  <img src="./gallery/rolling_scene.gif" width="80%" alt="Clouds forming and vanishing above a landscape that scrolls past">
</p>

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/CloudRenderer.git
cd CloudRenderer
uv sync
```

### Clearing the numba cache

If a run stops with `ModuleNotFoundError: No module named 'cloud_renderer.<module>'` after a `git pull`, clear the functions that numba compiled for the older version:

```bash
./clear_numba_cache.sh
```

The next run takes a little longer, because it compiles them again.

---

## Quick start

### Running the demos

| Demo | What it shows | Time |
|---|---|---|
| `uv run demos/demo_rendered_noise.py` | why clouds are white, in a cloud shaped from noise: path tracing, and the much quicker summed octaves that approximate it | half a minute |
| `uv run demos/demo_cloud_physics.py` | why clouds grow: relative temperature, cloud water, and upward velocity inside a tower | half a minute |
| `uv run demos/demo_rolling_scene.py` | both at work: a landscape and its clouds scrolling past | several minutes |

Each saves its figure in `demos/`.

Summed octaves are not path tracings with different numbers of scatterings. Every octave is the same calculation of a single scattering, but for each next one the cloud lets more of the light in, the droplets spread it more evenly, and it counts for less (Wrenninge, Kulla & Lundqvist 2013).

### Watching clouds form

```bash
uv run cloud_renderer view-scene --cloud-type cumulus_humilis
```

The ground keeps warming and moistening the air, so clouds form and vanish for as long as the window is open. The sky starts out clear, and the first low clouds form after 6 to 8 minutes of simulation time. Drag to rotate, drag with the right button or use the arrow keys to pan, scroll to zoom, press R to go back to the first view, and press escape to stop. The window can be resized; a larger one is as quick to draw, because the number of pixels that are drawn stays the same. The cloud types have their scientific names:

| Cloud type | What it looks like |
|---|---|
| `cumulus_humilis` | small, low puffs |
| `cumulus_mediocris` | medium puffs |
| `cumulus_congestus` (the default) | towers |

### Finding what your computer can keep up with

```bash
uv run cloud_renderer view-scene --cloud-type cumulus_mediocris --region-width-m 3200 --cell-width-m 50 --show-performance
```

`--show-performance` writes in the top right corner how fast the clouds change, how long the computer takes to draw a picture and to simulate the air for it, and which of the two holds the clouds back. The numbers are averages over the last 20 pictures. They are written in the terminal once more when you close the window, so you can compare runs.

Three options change how much work there is:

| Option | What it sets | Default in `view-scene` | Default in `view-rolling-scene` |
|---|---|---|---|
| `--region-width-m` | how far the region reaches | 6400 | 9600, along the direction of travel |
| `--cell-width-m` | how fine the detail is | 100 | 100 |
| `--playback-multiple` | how fast time passes | 1 | 1 |

The region must be a whole number of cells wide. To find your best settings, make the cells smaller until the clouds no longer change as fast as you like. Let each run go on for a few minutes, because it slows down as the sky fills with clouds.

The clouds and the pictures do not wait for each other. When drawing is slow, pictures skip ahead and come less often, but the clouds keep their pace. When the simulation is slow, the clouds fall behind the pace that was asked for.

Larger cells or a smaller region make both quicker. Fewer pixels make only drawing quicker; `NUM_PIXELS_X` and `NUM_PIXELS_Z` at the top of either script set how many there are. In `view-rolling-scene` with cells of 200 m on 4 cores, a quarter of the pixels took 67 ms per picture instead of 177 ms.

There are never more pictures per second than `SIMULATION_SETTINGS` asks for, which is `real_time_multiple` divided by `frame_time_s`: 10 in `view-rolling-scene`, and 6 in `view-scene`. A lower `frame_time_s` asks for more.

To keep the settings, put them in `SIMULATION_SETTINGS` in `commands/view_scene.py`, or in `ROLLING_DOMAIN` and `SIMULATION_SETTINGS` in `commands/view_rolling_scene.py`.

### Fast forwarding

`--playback-multiple` sets how fast time passes: 1 is the pace we recommend, 4 is four times as fast, and 0.5 is slow motion. It must be above 0, because the air cannot run backwards.

Each picture skips further ahead, while the simulation still takes the same small steps, so fast forwarding costs no accuracy. It does make the motion less smooth. A computer that cannot simulate that quickly falls short of the multiple, and shows fewer pictures per second.

### Changing the weather

```bash
uv run cloud_renderer view-scene --cloud-type cumulus_mediocris --changing-weather
```

This starts with cumulus mediocris, and keeps changing to another type of cloud at random. Without `--changing-weather`, the weather stays as it is until you press a key: 1, 2, or 3 changes to cumulus humilis, cumulus mediocris, or cumulus congestus and stays there, and 0 changes at random from then on. The title of the window says which type it is. `view-rolling-scene` works the same way.

`WeatherPattern` in `src/cloud_renderer/change_weather.py` sets how long a change takes (1 hour of simulation time), how long the weather stays steady in between (2 hours), which types to choose from, and the seed. To change these, give your own to `SIMULATION_SETTINGS`:

```python
SimulationSettings(
    weather_pattern=WeatherPattern(change_time_s=3600.0, steady_time_s=1800.0, seed=1),
)
```

### Simulating a single cloud

```bash
uv run cloud_renderer simulate-cloud --cloud-type cumulus_congestus
```

This takes a few minutes, and saves the cloud once per simulated minute in a folder inside the current one. To open a saved cloud without simulating it again, use:

```bash
uv run cloud_renderer view-cloud --file-path <path/to/cloud>.npz
```

### Changing the conditions

Each cloud type is a `CloudConditions` in `src/cloud_renderer/condition_types.py`, which sets properties such as the humidity, stability and wind shear of the air. Copy a type to change it, and add the copy to `CLOUD_TYPES`, so that every command accepts it, and the window gives it the next number key:

```python
import dataclasses

LEANING_CUMULUS_CONGESTUS: CloudConditions = dataclasses.replace(CUMULUS_CONGESTUS, wind_shear_per_s=0.004)
```

### Units

Lengths are in metres, and everything else is in SI units too, with angles in radians. A name ends with its unit: `ghost_length_m`, `speed_m_per_s`, `wind_shear_per_s`, `ground_heating_w_per_m2`. Water is in kg per kg of air, as in `surface_water_kg_per_kg`. Names without a unit are ratios, counts, or colours.

### Changing the region

A `Domain` sets how far the simulated region reaches, in metres, and how many cells it is divided into, separately along x, y and z. The live scene takes it from `SIMULATION_SETTINGS` in `commands/view_scene.py`, unless `--region-width-m` or `--cell-width-m` says otherwise, and `simulate-cloud` from `DOMAIN` in `commands/simulate_cloud.py`. This one puts more detail into a smaller region, and runs about three times slower than the default:

```python
Domain(
    extents_m=(3200.0, 3200.0, 9600.0),
    num_cells=(64, 64, 192),
)
```

Both commands warn about a region that may distort the clouds, such as a very narrow one, or one that is shorter than its clouds can grow. Nothing but the weather stops a cloud from rising, so cumulus humilis can do with 3 km, while cumulus congestus needs about 11 km.

### Clouds of ice

About 10 km up, every type of cloud has a layer of moist air where thin, wispy clouds of ice form. Their crystals fall slowly, and the wind pulls them into streaks. `CirrusLayer` in `src/cloud_renderer/condition_types.py` sets how high, how moist, and how windy it is, and `cirrus_layer=None` leaves it out, which also runs faster.

### Rain

Where a cloud holds more than 1 g of water per kg of air, it starts to rain. The drops sweep up more cloud on their way down, and partly evaporate below it. Without rain, the water that cumulus congestus carries up stays there as ice, and covers most of the sky after about 2 hours. The rain is not drawn. Its rates are at the top of `src/cloud_renderer/drop_rain.py`.

### Watching clouds pass by

```bash
uv run cloud_renderer view-rolling-scene --cloud-type cumulus_mediocris
```

Here the landscape and the clouds roll past together, and the landscape never repeats. The air is a closed ring that is longer than the view. The part out of sight is the ghost zone, where the clouds that left change before they come back in at the other end. Clouds need about half an hour to follow a change in the landscape, so they fit it better near the end where they leave.

About 10 minutes out of sight is enough, and the command warns when it is less. `ROLLING_DOMAIN` in `commands/view_rolling_scene.py` sets the region in view, the length of the ghost zone and the speed.

Water, grass, forests, and bare rock each warm and moisten the air at their own rate, and slopes that face the light warm it more, so clouds form more often over some places than over others. The hills do not block the wind. A `Landscape` in `ROLLING_SCENE_APPEARANCE`, in the same file, sets the hills and forests, and `contrast` in `LandscapeHeating` how strongly the air feels the differences. The rates of the ground are in `GROUND_TYPES` in `src/cloud_renderer/heat_ground.py`.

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
