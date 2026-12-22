# Does downscaling GRACE help? A test at 3,207 groundwater wells in Germany

GRACE satellites weigh the water stored on land, but they only see it about 300 km wide.
Many studies "downscale" GRACE to a few kilometres with machine learning and report better maps.
This project builds a typical downscaling for Germany (1° → 0.1°, about 10 km) and asks one question
the usual validation skips: **does the downscaled product match real wells better than plain GRACE does?**

**Answer: practically no.** At 3,204 wells (2002–2022) the downscaled storage agrees with the wells as well as the
original 1° GRACE cell, not better (median r 0.61 vs 0.60). Inside a 1° cell it says almost nothing about how one well
differs from its neighbours. A published product (Li & Kusche 2026, 0.25°), tested at the same wells, gives the same
picture: its detail adds nothing to its own 1° average and +0.004 to its 3° average.

![Correlation with wells](figures/f1_correlation_with_wells.png)

## Key results

| | |
|---|---|
| **Downscaled vs. 1° GRACE at the wells** | median change in correlation **−0.002** (95 % interval −0.005 to +0.002). Better at 46 % of wells, worse at 54 %. Annual means: **0.000**. |
| Downscaled vs. smoothly interpolated GRACE | the same: −0.002 (−0.006 to +0.002) |
| **Within one 1° cell** (55 cells with ≥ 5 wells) | does the product know which wells deviate from the cell's average? Median r **0.04**, close to zero (interval 0.02 to 0.06). |
| ERA5-Land soil water alone, no GRACE | matches the wells as well as GRACE (r 0.60 monthly, 0.62 without the seasonal cycle). GRACE is slightly better only for annual means (0.64 vs 0.60). |
| **"Groundwater" = GRACE − soil water − snow** | correlates **negatively** with the wells (r −0.24). ERA5-Land's soil water and snow swing more than GRACE's total storage (standard deviation 8.0 vs 6.3 cm; larger at 91 % of wells), so the subtraction leaves mostly "minus soil". |
| Trends 2003–2022 | GRACE loses most water in the south (−6.8 cm per decade south of 48.5° N, −3.8 north of 52.5° N). The wells show the opposite: −2 cm per decade in the south, −13 in the north (Spearman −0.25). |
| Model check at the GRACE scale | R² 0.69 on unseen regions, but **−0.29 on the unseen years 2019–2026**: the model misses part of the storage loss GRACE shows after 2018. ERA5-Land has no groundwater, which is a likely reason. |

![Trends](figures/f2_trends_grace_vs_wells.png)

## A published product at the same wells

Li & Kusche (2026) downscale JPL mascons to 0.25° worldwide with an LSTM and report a better match at 63 % of 26,881 wells.
Here their product is tested at 3,156 wells and 214 months. The reference is their own product averaged back to 1° and 3°,
so only the added detail differs.

![Added detail](figures/f4_added_detail.png)

| median r with the wells | monthly | no seasonal cycle | annual |
|---|---:|---:|---:|
| Li & Kusche, 0.25° | **0.647** | **0.644** | **0.672** |
| the same, averaged to 1° | 0.645 | 0.644 | 0.669 |
| the same, averaged to 3° | 0.640 | 0.642 | 0.666 |
| COST-G GRACE, 1° cell | 0.604 | 0.598 | 0.644 |
| this project, 0.1° | 0.608 | 0.588 | 0.643 |
| ERA5-Land soil water, no GRACE | 0.601 | 0.614 | 0.600 |

- **It is the best product here**, but not because of the detail: averaged to 3°, it still beats the COST-G cell.
  The advantage comes with the JPL mascon solution or their model, not with the 0.25° grid.
- **The detail helps a little against 3°:** +0.004 (95 % interval +0.002 to +0.011), better at 57 % of wells. Against 1°: 0.000.
- **Inside 3° blocks** it does carry some local signal (r 0.14), about the same as ERA5-Land soil water alone (r 0.16).
- The original JPL mascon grid was not tested; the 3° average of the downscaled product stands in for it.

## Method

1. **Data**
   - GRACE / GRACE-FO terrestrial water storage, COST-G GravIS RL02 (GFZ), 1° grid, April 2002 – July 2026.
   - ERA5-Land monthly means, 0.1°: precipitation, evaporation, potential evaporation, runoff, temperature,
     snow and soil water in four layers (0–289 cm), 2001–2026, Central Europe (2–20° E, 44–57° N).
   - 3,207 groundwater wells with weekly levels 1991–2022 from all federal states (GEMS-GER, Ohmer et al. 2026),
     averaged to months. **The wells are never used for training or tuning**; the model settings were fixed in advance.
2. **Downscaling** (the common statistical recipe, e.g. Pascal et al. 2022)
   - 18 features per month on the 0.1° grid: snow, soil water (also 1, 3 and 6 months earlier), weather anomalies,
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
- **The fine detail comes from the predictors.** GRACE carries no information below its resolution, so the detail in a downscaled map
  is as good as the weather and soil data behind it.
- **Subtracting model soil water to get groundwater is fragile.** It only works if the model's soil storage has the right amplitude.
- **Germany is a hard case:** many wells, small differences between regions, and a GRACE trend whose south-north gradient
  the wells do not share. That gradient is consistent with signal leaking in from the Alps (glacier loss), but this study does not prove it.

## Limits

- Two products were tested: one common recipe (gradient boosting + residual correction) and one published product.
  The result holds for Germany; regions with strong local pumping may differ.
- Wells measure the water level at one point; GRACE and ERA5-Land are area averages. Correlation ignores the storage coefficient.
- ERA5-Land has no groundwater and no human water use (pumping, irrigation, mining drainage).

## Run it

```bash
./run.sh scripts/01_era5land.py      # ERA5-Land download (needs a free CDS key in ~/.cdsapirc), ~5 MB a year
./run.sh scripts/02_inputs.py        # GRACE subset + monthly wells (from the groundwater-drought-germany project)
./run.sh scripts/03_downscale.py     # model, 0.1° fields, checks at the GRACE scale
./run.sh scripts/04_validate.py      # scores at the wells
./run.sh scripts/06_published_product.py JPL_mascon_downscaled-v2.0.nc   # Li & Kusche product, 2 GB, Zenodo 17265162
./run.sh scripts/05_figures.py
```
The well data (GEMS-GER) are not redistributed here; get them from the original source.

## Sources

- Boergens, E., Dobslaw, H., Dill, R. (2026): COST-G GravIS RL02 Level-3 TWS. GFZ. doi:10.5880/COST-G.GRAVIS_02_L3_TWS
- Muñoz-Sabater, J. et al. (2021): ERA5-Land. Earth System Science Data 13, 4349–4383. Copernicus Climate Change Service.
- Ohmer, M. et al. (2026): GEMS-GER, groundwater levels and features for Germany.
- Pascal, C. et al. (2022): Evaluating downscaling methods of GRACE data: a case study over a fractured crystalline aquifer in southern India. HESS 26, 4169–4186.
- Li, F., Kusche, J. (2026): Reproducing GRACE total water storage change at finer spatial scales. GRL 53, e2025GL119881. Data: doi:10.5281/zenodo.17265162 (CC BY 4.0).

Ayoub Oihi · [ayouboihi.com](https://ayouboihi.com) · MIT licence
