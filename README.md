# NeuralTerm

Watch a Python training loop in your terminal or in a separate desktop window. One call per batch updates the progress bar, batch grid, loss, accuracy, throughput and ETA. Your training code owns the model and the data.

![NeuralTerm desktop window showing five simulated epochs with a spiral batch grid, falling loss and rising accuracy](docs/images/training.gif)

**[Style gallery](docs/STYLES.md)** · **[Simulated training](test.py)** · **[PyTorch example](examples/train_torch.py)** · **[Static preview](docs/images/dashboard.png)**

## Try it in 15 seconds

Use Python 3.10 or newer. Download the source ZIP, extract it and open the directory containing `test.py` and `pyproject.toml` in your editor. Run this in the integrated terminal.

```sh
python test.py
```

This simulates five epochs on the CPU. The terminal version runs straight from the folder with no external packages. Here is a rendered terminal frame from the same simulation. Glyphs and spacing vary by font.

![Unicode terminal preview with progress, batch grid, loss and accuracy](docs/images/terminal.png)

## Install in your project

Run **one** of the commands below from the extracted directory, using the Python environment that trains your model.

| Display | Local installation | Demo |
| --- | --- | --- |
| `ui.terminal()` | `python -m pip install .` | `python test.py` |
| `ui.graphics()` | `python -m pip install ".[graphics]"` | `python test.py --renderer graphics` |

The graphics extra includes the terminal renderer, Pillow and Matplotlib. The separate window uses Tk and a desktop display. Run `python -m tkinter` to check Tk support. For development, use `python -m pip install -e ".[graphics]"` so edits take effect without reinstalling.

If you have the wheel instead, run `python -m pip install ./neuralterm-0.5.0-py3-none-any.whl` for the terminal or `python -m pip install "./neuralterm-0.5.0-py3-none-any.whl[graphics]"` for both modes.

## Connect a training loop

```python
from neuralterm import ui

with ui.terminal(epochs=5, batches=len(train_loader)) as run:
    for epoch in range(5):
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            accuracy = (logits.detach().argmax(dim=1) == targets).float().mean()
            run.update(loss=loss.item(), accuracy=accuracy.item())
```

This snippet assumes a PyTorch classifier with integer class labels. The [complete example](examples/train_torch.py) creates its own dataset, model and optimizer. With PyTorch and NeuralTerm installed, run `python examples/train_torch.py`. For regression, omit `accuracy` and the loss chart gets more room.

- Set `batches` to the number of updates **per epoch**. Call `update` once per completed batch. NeuralTerm infers the counters.
- Pass a finite scalar loss and optional accuracy in the range `0.0` to `1.0`. For 93%, pass `0.93`. Displayed values are the ones you supply.
- The bar tracks the entire run. The matrix resets each epoch. Up to 96 batches get individual cells. Larger epochs share 96 cells, while the numeric count stays exact.
- Charts keep up to 512 recent samples. Reducing `fps` limits redraws while preserving metric updates. Use `fps=2` for a lighter display.

## Choose a display and a style

Replace `ui.terminal` with `ui.graphics` to open a desktop window. To keep the choice in a config file or CLI flag, use `ui.dashboard` and pass a renderer name.

```python
from neuralterm import ui

RENDERER = "terminal"  # or "graphics"

with ui.dashboard(
    name="Classifier",
    epochs=1,
    batches=3,
    renderer=RENDERER,
    theme="rose",
    batch_theme="orchid",
    loss_theme="mint",
    accuracy_theme="ice",
    bar_style="silk_threads",
    batch_style="spiral",
    chart_style="phosphor_line",
    spinner_style="helix",
    fps=6,
) as run:
    for loss, acc in [(1.2, 0.41), (0.8, 0.62), (0.47, 0.81)]:
        run.update(loss=loss, accuracy=acc)
```

Switch mid-run with `run.set_renderer("graphics")` or `run.set_renderer("terminal")`. The dashboard keeps its counters and history. With the graphics extra installed, `run.snapshot().save("training.png")` exports the latest frame after any update, even without a display.

![NeuralTerm palette swatches and selected progress bars, batch grids, charts and spinners](docs/images/styles.png)

`theme` colors the progress bar and spinner. The other three palettes can be set independently. Choose `monochrome`, `ice`, `orchid`, `mint`, `ember`, `phosphor`, `rose` or `gold`. See the [full gallery of 74 styles](docs/STYLES.md) for all names, custom colors and standalone widgets.

```sh
python -m neuralterm --list
python -m neuralterm bars --style grain_front --theme gold --animate
python -m neuralterm spinners --renderer graphics --animate
python -m neuralterm batches --preview batches.png
```

The gallery uses synthetic data. Window previews and PNG export need the graphics extra.

## Runtime notes

- **VS Code** — Choose the same Python interpreter for installation and execution. Use *Run Python File in Terminal*. Output panels and redirected logs get plain text summaries. Check the imported copy with `python -c "import neuralterm as nt; print(nt.__version__, nt.__file__)"`.
- **Small terminals** — Try at least 80 columns and 16 lines to see all three panels. Narrow windows prioritize counts and loss. Use a font with Unicode Braille and block glyphs.
- **Desktop** — Run the dashboard on the main thread. The window refreshes on batch updates and closes when the context ends. Long batches can delay interaction. Closing the window early switches back to the terminal. If Tk, graphics packages or a display are missing, the training dashboard reports the issue and continues in the terminal.
- **Upgrading from 0.4.x** — `renderer="graphics"` now opens a separate window. The previous enhanced ANSI mode is available as `renderer="ansi"`. Inline image protocols are opt-in. The two recommended modes both work without inline images.

## Development

```sh
python -m pip install -e ".[graphics]"
python -m unittest discover -s tests -v
python -m tools.render_gallery
python -m pip wheel --no-deps --wheel-dir dist .
```

Set `NEURALTERM_GUI_TEST=1` on a desktop to include the real Tk window test. The default suite also runs without graphics dependencies and skips optional tests.
