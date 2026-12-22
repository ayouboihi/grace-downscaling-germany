# Does downscaling GRACE help? A test at 3,207 groundwater wells in Germany

GRACE satellites weigh the water stored on land, but they only see it about 300 km wide.
Many studies "downscale" GRACE to a few kilometres with machine learning and report better maps.
This project builds a typical downscaling for Germany (1° → 0.1°, about 10 km) and asks one question
the usual validation skips: **does the downscaled product match real wells better than plain GRACE does?**

**Answer: no.** At 3,204 wells (2002–2022) the downscaled storage agrees with the wells exactly as well as the
original 1° GRACE cell (median r 0.61 vs 0.60). Inside a 1° cell it cannot tell which wells rise and which fall.
The detail it adds comes from the weather model, not from GRACE.

![Correlation with wells](figures/f1_correlation_with_wells.png)

## Key results

| | |
|---|---|
| **Downscaled vs. 1° GRACE at the wells** | median change in correlation **−0.002** (95 % interval −0.005 to +0.002). Better at 46 % of wells, worse at 54 %. Annual means: **0.000**. |
| Downscaled vs. smoothly interpolated GRACE | the same: −0.002 (−0.006 to +0.002) |
| **Within one 1° cell** (55 cells with ≥ 5 wells) | does the product know which wells deviate from the cell's average? Median r **0.04**, practically zero. |
| ERA5-Land soil water alone, no GRACE | matches the wells as well as GRACE (r 0.60 monthly, 0.62 without the seasonal cycle). GRACE is slightly better only for annual means (0.64 vs 0.60). |
| **"Groundwater" = GRACE − soil water − snow** | correlates **negatively** with the wells (r −0.24). ERA5-Land's soil water swings more than GRACE's total storage, so the subtraction leaves mostly "minus soil". |
| Trends 2003–2022 | GRACE loses most water towards the Alps (up to −7 cm per decade in the south). The wells show no such gradient: across wells the GRACE trend pattern is even slightly opposite (Spearman −0.25). |
| Model check at the GRACE scale | R² 0.69 on unseen regions, but **−0.29 on the unseen years 2019–2026**: after 2018 GRACE shows a storage loss that ERA5-Land, which has no groundwater, cannot explain. |

![Trends](figures/f2_trends_grace_vs_wells.png)

## Method

1. **Data**
   - GRACE / GRACE-FO terrestrial water storage, COST-G GravIS RL02 (GFZ), 1° grid, April 2002 – July 2026.
   - ERA5-Land monthly means, 0.1°: precipitation, evaporation, potential evaporation, runoff, temperature,
     snow and soil water in four layers (0–289 cm), 2001–2026, Central Europe (2–20° E, 44–57° N).
   - 3,207 groundwater wells with weekly levels 1991–2022 from all federal states (GEMS-GER, Ohmer et al. 2026),
     averaged to months. **The wells are never used for training or tuning**; the model settings were fixed in advance.
2. **Downscaling** (the common statistical recipe, e.g. Pascal et al. 2022)
   - 18 features per month on the 0.1° grid: soil water and snow (with 1-, 3- and 6-month lags), weather anomalies,
     precipitation minus evaporation summed over 3, 6, 12, 24 and 48 months, runoff over 12 months, season.
   - The features are averaged to the 1° GRACE cells (179 cells, 257 months), and a gradient-boosting model learns GRACE from them.
   - The model runs on the 0.1° grid; the per-cell difference GRACE − model is added back by bilinear interpolation,
     so the fine field still averages to GRACE (mean error 0.3 cm).
3. **Validation at the wells**, five products at each well's 0.1° point: the 1° GRACE cell, GRACE interpolated smoothly,
   the downscaled field, the ERA5-Land model alone, and ERA5-Land soil water alone.
   - Pearson r of monthly series, of anomalies without the seasonal cycle, and of annual means (≥ 120 months, ≥ 12 years).
   - Gains are compared per well. Intervals come from a bootstrap over 1° cells, because nearby wells are not independent.
   - Sub-cell test: within each cell, each well's deviation from the cell's mean well is correlated with the product's deviation.

## Why this matters

- **Validation against the original resolution is the only fair test.** A downscaled product can correlate well with wells
  (here r ≈ 0.6) and still add nothing, because the 1° cell already scores the same. Pascal et al. (2022) made the same point.
- **The fine detail comes from the predictors.** GRACE carries no information below its resolution, so a downscaled map is as
  good as the hydrological model behind it, and ERA5-Land alone already scores like GRACE.
- **Subtracting model soil water to get groundwater is fragile.** It only works if the model's soil storage has the right amplitude.
- **Germany is a hard case:** many wells, small differences between regions, and a GRACE trend whose south-north gradient
  the wells do not share. That gradient is consistent with signal leaking in from the Alps (glacier loss), but this study does not prove it.

## Limits

- One downscaling recipe (gradient boosting + residual correction) was tested. Newer methods, such as the iterative method of
  Li & Kusche (2026, 0.25°, global), report gains at 63 % of 26,881 wells worldwide; their product was not tested here.
- Wells measure the water level at one point; GRACE and ERA5-Land are area averages. Correlation ignores the storage coefficient.
- ERA5-Land has no groundwater and no human water use (pumping, irrigation, mining drainage).

## Run it

```bash
./run.sh scripts/01_era5land.py      # ERA5-Land download (needs a free CDS key in ~/.cdsapirc), ~25 MB a year
./run.sh scripts/02_inputs.py        # GRACE subset + monthly wells (from the groundwater-drought-germany project)
./run.sh scripts/03_downscale.py     # model, 0.1° fields, checks at the GRACE scale
./run.sh scripts/04_validate.py      # scores at the wells
./run.sh scripts/05_figures.py
```
The well data (GEMS-GER) are not redistributed here; get them from the original source.

## Sources

- Boergens, E., Dobslaw, H., Dill, R. (2026): COST-G GravIS RL02 Level-3 TWS. GFZ. doi:10.5880/COST-G.GRAVIS_02_L3_TWS
- Muñoz-Sabater, J. et al. (2021): ERA5-Land. Earth System Science Data 13, 4349–4383. Copernicus Climate Change Service.
- Ohmer, M. et al. (2026): GEMS-GER, groundwater levels and features for Germany.
- Pascal, C. et al. (2022): Evaluating downscaling methods of GRACE data: a case study over a fractured crystalline aquifer in southern India. HESS 26, 4169–4186.
- Li, F., Kusche, J. (2026): Reproducing GRACE total water storage change at finer spatial scales. GRL 53, e2025GL119881.

Ayoub Oihi · [ayouboihi.com](https://ayouboihi.com) · MIT licence
