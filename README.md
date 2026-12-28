# Tyre pressure and tread life model

Supplementary material for the paper "Data-Driven Assessment of Tyre Pressure Deviations and Estimated Tread Life Loss in Mining Haul Trucks".

| File | Content |
|---|---|
| `table1_counts.csv` | Number of readings by class and source (125 readings, aggregated, no tyre or truck identifiers) |
| `life_curves.csv` | Points of the tread life curve of the manufacturer guide and of the chart used at the mine |
| `tyre_pressure_model.py` | All calculations: Table 1, comparison of the sources, bootstrap intervals, correlation check, tyre demand, Table 2, Figure 2 |
| `results.txt` | Output of the program |

## Run

    pip install -r requirements.txt
    python tyre_pressure_model.py > results.txt

The random generator is PCG64 with seed 2026, started anew in every section. The results were obtained with NumPy 2.5.3. Another NumPy version may change the last digit of the simulated values.

## Definitions for Table 2

- true deviation: the simulated deviation of the cold pressure, in % of the norm
- reading: the deviation after the gauge error (1% of the norm), the temperature shift of +20 K, the temperature error (3 K) and compensation
- true cases, their loss: share of cases whose true deviation meets the condition, and their share in the total modelled loss
- detected, their loss: the same two shares when the condition is applied to the reading
- missed: share of the true cases that the reading does not show
- unjustified ("False" in the paper): share of all other cases in which the reading meets the condition

The classes are widened by 0.5 points on each side for this table. The class "None" then covers -0.5% to +0.5%.

The bootstrap intervals are conditional on the 125 readings and on the life curve. They are not confidence intervals for the fleet.
