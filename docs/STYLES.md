# NeuralTerm style gallery

[Back to the README](../README.md)

These examples use the pixel renderer with sample data. The terminal packs each group of eight dots into a Unicode Braille character. Its colors and shapes depend on your font and terminal.

## Palettes

| Name | Low | Mid | High |
| --- | --- | --- | --- |
| `monochrome` | `#5B626D` | `#DADFEA` | `#FFFFFF` |
| `ice` | `#2744A5` | `#4EABFF` | `#B6E8FF` |
| `orchid` | `#4A2A9F` | `#926FF7` | `#F2B8FF` |
| `mint` | `#175B4C` | `#3CD3B0` | `#C2FFDE` |
| `ember` | `#821B23` | `#F55130` | `#FFDD75` |
| `phosphor` | `#2B572F` | `#96DA57` | `#EDFFA6` |
| `rose` | `#772447` | `#F06191` | `#FFD0A9` |
| `gold` | `#643C18` | `#E19E3F` | `#FFEEA8` |

Supply a custom RGB palette to any theme argument.

```python
from neuralterm import Palette, ProgressBar

lagoon = Palette((13, 53, 74), (31, 191, 176), (226, 255, 215))
print(ProgressBar(theme=lagoon, style="grain_front").render(64).ansi())
```

## Progress bars (24)

Use `bar_style` on a dashboard or `ProgressBar(style=...)`.

`solid_block`, `dither_edge`, `vertical_scan`, `dot_gradient`, `ion_bands`, `silk_threads`, `checker_bloom`, `grain_front`, `liquid_edge`, `signal_pulse`, `led_bank`, `terminal_blocks`, `diamond_chain`, `twin_rail`, `phosphor_trace`, `binary_stream`, `braille_tide`, `packet_flow`, `spectrum`, `hatching`, `dotted_ruler`, `mosaic`, `falling_bits`, `orbit_rail`

![Progress bars](images/bars.png)

## Batch grids (10)

Use `batch_style` or `BatchMatrix(total, style=...)`. The brightest marker indicates the next cell. In `heat_cells` the color of each completed cell reflects its loss relative to other completed cells in this epoch. For grouped batches the grid samples the loss at each cell boundary.

`raster`, `serpentine`, `column_scan`, `spiral`, `radial_bloom`, `diagonal_sweep`, `shuffled`, `heat_cells`, `braille_blocks`, `led_matrix`

![Batch grids](images/batches.png)

## Spinners (24)

Use `spinner_style` or `Spinner(style=...)`. Run `python -m neuralterm spinners --animate` for motion.

`orbit`, `helix`, `scanner`, `rain`, `core`, `ripple`, `spark`, `cascade`, `equalizer`, `serpent`, `lattice`, `quads`, `breathing`, `glyph`, `crosshair`, `trident`, `comet`, `tide`, `packet`, `clock`, `cell_bloom`, `flux`, `heartbeat`, `steps`

![Spinners](images/spinners.png)

## Charts (10)

Use `chart_style` for the loss chart. The desktop dashboard draws `dither_area` and `phosphor_line` with Matplotlib. The standalone widget previews below use dot rendering. `dual_trace` and `stacked_bands` require multiple series and are only available through `Chart`.

`dither_area`, `pixel_skyline`, `phosphor_line`, `dual_trace`, `stacked_bands`, `dot_histogram`, `scatter_field`, `stair_plot`, `waveform`, `dot_columns`

![Charts](images/charts.png)

## Activation maps (6)

Pass a rectangular 2D array of numbers to `ActivationMap.render`. These standalone widgets display the values you supply. They do not attach hooks to your model.

`layer_heatmap`, `attention_matrix`, `weight_distribution`, `latent_field`, `feature_planes`, `layer_flow`

![Activation maps](images/fields.png)

## Standalone widgets

```python
from neuralterm import ActivationMap, Chart, stack

chart = Chart(style="dual_trace", theme="ice")
loss = chart.render([1.3, 0.9, 0.5], series=[[1.4, 1.1, 0.8]])
field = ActivationMap(style="attention_matrix", theme="mint")
attention = field.render([[0.7, 0.3], [0.2, 0.8]])
print(stack(loss, attention, gap=1).ansi())
```
