# Does downscaling GRACE help? A test at 3,207 groundwater wells in Germany

GRACE satellites weigh the water stored on land, but they only see it about 300 km wide.
Many studies "downscale" GRACE to a few kilometres with machine learning and report better maps.
This project builds a typical downscaling for Germany (1° → 0.1°, about 10 km) and asks one question
the usual validation skips: **does the downscaled product match real wells better than plain GRACE does?**

**Answer: practically no.** At 3,204 wells (2002–2022) the downscaled storage agrees with the wells no better than the
original 1° GRACE cell (median r 0.60 for both). Two published 0.25° products, tested at the same wells, give the same
picture: their fine detail changes the match by 0.005 or less compared with their own 1° or 3° average (annual means: up to 0.009).

![Correlation with wells](figures/f1_correlation_with_wells.png)

## Key results

| | |
|---|---|
| **Downscaled vs. 1° GRACE at the wells** | median change in correlation **−0.005** (95 % interval −0.008 to −0.003), better at 37 % of wells. Without the exact mass offset it is −0.002 (−0.005 to +0.002): no difference. |
| **Within one 1° cell** (55 cells with ≥ 5 wells) | does the product know how a well deviates from the cell's average? Median r **0.03**, close to zero. |
| **Guessing a hidden GRACE cell** | plain interpolation is off by **0.25 cm**, the downscaling chain by **1.11 cm**. With a whole 3° block hidden: 0.68 against 1.45 cm. |
| ERA5-Land soil water alone, no GRACE | matches the wells about as well as the GRACE cell (r 0.60 monthly). |
| **"Groundwater" = GRACE − ERA5-Land soil water − snow** | correlates **negatively** with the wells (r −0.24). ERA5-Land soil water and snow swing more than GRACE's total storage (standard deviation 8.0 vs 6.3 cm; larger at 91 % of wells), so the subtraction leaves mostly "minus soil". |
| **GLDAS-2.2 groundwater** | does not have this problem (r 0.59): storage and soil water come from one model that also assimilates GRACE. |
| Trends 2003–2022 | GRACE loses most water in the south (−6.8 cm per decade south of 48.5° N, −3.8 north of 52.5° N). The wells show the opposite: −2 cm per decade in the south, −13 in the north. Li & Kusche and GLDAS inherit the GRACE pattern. |
| Model check at the GRACE scale | R² 0.69 on unseen regions, but **−0.29 on the unseen years 2019–2026**: the model misses part of the storage loss GRACE shows after 2018. ERA5-Land has no groundwater, which is a likely reason. |

![Trends](figures/f2_trends_grace_vs_wells.png)

## Two published products at the same wells

- **Li & Kusche (2026):** JPL mascons downscaled to 0.25° worldwide with an LSTM. They report a better match at 63 % of 26,881 wells.
- **GLDAS-2.2 groundwater storage:** 0.25°, a land surface model that assimilates GRACE. Khadiri et al. (2026) downscale it to
  0.01° in Morocco, Tunisia and Jordan and find no improvement at their 21 wells.

All products are compared at 3,151 wells in the 206 months they share (2003–2022). The reference is each product averaged back
to 1° and 3°, so only the added detail differs.

![Added detail](figures/f4_added_detail.png)

| median r with the wells | monthly | no seasonal cycle | annual |
|---|---:|---:|---:|
| Li & Kusche, 0.25° | **0.630** | 0.601 | **0.660** |
| the same, averaged to 1° | 0.629 | **0.602** | 0.658 |
| the same, averaged to 3° | 0.623 | 0.600 | 0.654 |
| GLDAS-2.2 groundwater, 0.25° | 0.590 | 0.567 | 0.633 |
| the same, averaged to 1° | 0.591 | 0.579 | 0.634 |
| the same, averaged to 3° | 0.587 | 0.581 | 0.641 |
| COST-G GRACE, 1° cell | 0.592 | 0.557 | 0.633 |
| this project, 0.1° | 0.589 | 0.545 | 0.626 |
| ERA5-Land soil water, no GRACE | 0.593 | 0.594 | 0.609 |

- **Li & Kusche is the best GRACE product here**, but not because of the detail: averaged to 3°, it still scores higher than the
  COST-G cell. The advantage comes with the JPL mascon solution or their model, not with the 0.25° grid.
- **Its detail helps a little against 3°:** +0.005 (95 % interval +0.003 to +0.012), better at 58 % of wells. Against 1°: 0.000.
- **The GLDAS detail does not help:** −0.003 against 1°, and for annual means it is slightly worse than its own 3° average (−0.009).
- **Inside 3° blocks** both carry some local signal (r 0.15 and 0.13), about the same as ERA5-Land soil water alone (r 0.17).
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
   - The model runs on the 0.1° grid; the per-cell difference GRACE − model is added back by bilinear interpolation
     (mean error 0.3 cm), then a small offset per cell makes the fine field average exactly to GRACE.
3. **Validation at the wells**, five products at each well's 0.1° point: the 1° GRACE cell, GRACE interpolated smoothly,
   the downscaled field, the ERA5-Land model alone, and ERA5-Land soil water alone.
   - Pearson r of monthly series, of anomalies without the seasonal cycle, and of annual means (≥ 120 months, ≥ 12 years).
   - Gains are compared per well. Intervals come from a bootstrap over 1° cells, because nearby wells are not independent.
   - Hidden-cell test (idea from Khadiri et al. 2026): cells are left out of training and residual correction, then guessed.
     GRACE is smooth by construction, which favours interpolation.
   - Sub-cell test: within each cell, each well's deviation from the cell's mean well is correlated with the product's deviation.

## Why this matters

- **Validation against the original resolution is the only fair test.** A downscaled product can correlate well with wells
  (here r ≈ 0.6) and still add nothing, because the 1° cell already scores the same. Pascal et al. (2022) made the same point,
  and Khadiri et al. (2026) see the same at 21 wells.
- **The fine detail comes from the predictors.** GRACE carries no information below its resolution, so the detail in a downscaled map
  is as good as the weather and soil data behind it.
- **Subtracting model soil water to get groundwater is fragile.** It only works if the model's soil storage has the right amplitude.
  A groundwater term from one consistent model (GLDAS-2.2) avoids the problem.
- **Germany is a hard case:** many wells, small differences between regions, and a GRACE trend whose south-north gradient
  the wells do not share. That gradient is consistent with signal leaking in from the Alps (glacier loss), but this study does not prove it.

## Limits

- Three products were tested: one common recipe (gradient boosting + residual correction) and two published ones.
  The result holds for Germany; regions with strong local pumping may differ.
- Wells measure the water level at one point; GRACE and ERA5-Land are area averages. Correlation ignores the storage coefficient.
- ERA5-Land has no groundwater and no human water use (pumping, irrigation, mining drainage).

## Run it

```bash
./run.sh scripts/01_era5land.py      # ERA5-Land download (needs a free CDS key in ~/.cdsapirc), ~5 MB a year
./run.sh scripts/02_inputs.py        # GRACE subset + monthly wells (from the groundwater-drought-germany project)
./run.sh scripts/03_downscale.py     # model, 0.1° fields, checks at the GRACE scale
./run.sh scripts/03b_withheld.py     # hidden-cell test against plain interpolation
./run.sh scripts/04_validate.py      # scores at the wells
./run.sh scripts/07_gldas.py <project>   # GLDAS-2.2 from Google Earth Engine (needs a registered project)
./run.sh scripts/06_published_product.py JPL_mascon_downscaled-v2.0.nc   # Li & Kusche product, 2 GB, Zenodo 17265162
./run.sh scripts/05_figures.py
```
The well data (GEMS-GER) are not redistributed here; get them from the original source.

## Sources

- Boergens, E., Dobslaw, H., Dill, R. (2026): COST-G GravIS RL02 Level-3 TWS. GFZ. doi:10.5880/COST-G.GRAVIS_02_L3_TWS
- Muñoz-Sabater, J. et al. (2021): ERA5-Land. Earth System Science Data 13, 4349–4383. Copernicus Climate Change Service.
- Ohmer, M. et al. (2026): GEMS-GER, groundwater levels and features for Germany.
- Pascal, C. et al. (2022): Evaluating downscaling methods of GRACE data: a case study over a fractured crystalline aquifer in southern India. HESS 26, 4169–4186.
- Khadiri, Y. et al. (2026): Machine learning-based downscaling of GLDAS-derived groundwater storage in semi-arid regions. Sustainability 18, 13097.
- Li, B. et al. (2019): Global GRACE data assimilation for groundwater and drought monitoring. Water Resources Research 55, 7564–7586 (GLDAS-2.2).
- Li, F., Kusche, J. (2026): Reproducing GRACE total water storage change at finer spatial scales. GRL 53, e2025GL119881. Data: doi:10.5281/zenodo.17265162 (CC BY 4.0).

Ayoub Oihi · [ayouboihi.com](https://ayouboihi.com) · MIT licence
