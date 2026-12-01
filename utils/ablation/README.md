# Ablation plots

`plot_ablation_dice.py` compares validation Dice scores from a W&B CSV export by ablation ID and noise level. For each NST iteration (50 epochs by default), it selects runs with values for every expected epoch, averages those seeds per epoch, and plots the best mean Dice for that iteration and overall. A run with even one missing value is excluded from the entire iteration.

Requires `pandas`, `numpy`, and `matplotlib`.

```bash
python utils/ablation/plot_ablation_dice.py wandb_export.csv --save dice.png
```

Alternatively, pass a directory to combine all directly contained `*.csv` files,
aligned by validation step:

```bash
python utils/ablation/plot_ablation_dice.py exports/ --save dice.png
```

Add `--show-counts` to label each point in the iteration plot with `n=<count>`:

```bash
python utils/ablation/plot_ablation_dice.py wandb_export.csv --show-counts --save dice.png
```

The count is the number of runs that completed every expected epoch in that
iteration, so it can vary between iterations. If no run is complete, the point
carries forward the last available iteration's value, is marked with an `x`, and
shows `n=0`. Leading iterations without complete runs remain empty.

Add `--show-values` to label each point with its Dice value (six decimal places).
It can be combined with `--show-counts`; the value and count then appear on
separate lines next to each point, including carried points.

Add `--show-variance` to display the spread across seeds as a shaded band and
error bars of ±1 standard deviation in the iteration plot, and as error bars in
the overall bar plot:

```bash
python utils/ablation/plot_ablation_dice.py wandb_export.csv --show-variance --save dice.png
```

The sample variance (`ddof=1`) is calculated across complete runs at the epoch
with the best mean Dice in each iteration. Its square root is used for plotting
so the spread has the same units as Dice. Overall bars use the spread from the
iteration that provided their best mean Dice (the first one in case of a tie).
At least two complete runs are needed; single-run and carried points have no
band or error bar. This option can be combined with the other flags.

Use `--max-iteration N` to include only NST iterations 1 through N (inclusive).
This limits the iteration plot, the printed summary, and the overall best values
in the bar plot. Later iterations do not contribute to any result. The default
includes all available iterations.

```bash
python utils/ablation/plot_ablation_dice.py wandb_export.csv --show-values --show-counts --max-iteration 3 --save dice.png
```
