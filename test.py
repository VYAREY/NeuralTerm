"""Simulate five epochs. Run python test.py or python test.py --renderer graphics."""
import argparse
import math
import random
import time

from neuralterm import ui

RENDERER = "terminal"  # Change to "graphics" for a desktop window.
EPOCHS, BATCHES = 5, 48


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=["terminal", "graphics"], default=RENDERER)
    parser.add_argument("--delay", type=float, default=0.055, help="seconds per batch")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")
    rng = random.Random(42)
    with ui.dashboard(
        name="ResNet-18 / simulated training",
        epochs=EPOCHS,
        batches=BATCHES,
        renderer=args.renderer,
        theme="rose",
        bar_style="silk_threads",
        batch_style="spiral",
        chart_style="phosphor_line",
        spinner_style="helix",
        fps=8,
    ) as run:
        for epoch in range(EPOCHS):
            for batch in range(BATCHES):
                progress = (epoch * BATCHES + batch + 1) / (EPOCHS * BATCHES)
                loss = 1.94 * math.exp(-4.2 * progress) + 0.1 + rng.uniform(-0.034, 0.034)
                accuracy = 0.97 - 0.84 * math.exp(-4 * progress) + rng.uniform(-0.018, 0.018)
                time.sleep(args.delay)
                run.update(loss=loss, accuracy=accuracy)


if __name__ == "__main__":
    main()
