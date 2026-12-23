# Downscaling GRACE groundwater for Germany, checked at 3,200 wells

GRACE satellites weigh the water stored on land, but they only see it about 300 km wide.
Many studies "downscale" GRACE to a few kilometres with machine learning. This project asks two questions for Germany:

1. **Does the usual recipe help?** No. It matches real wells no better than plain GRACE does.
2. **What does work?** Letting the model **learn from wells**, with GRACE as one input next to local weather, aquifer and soil.
   In regions and years it never saw, an LSTM network reaches a median correlation of **0.80 at single wells (GRACE: 0.65)**
   and **0.95 for regions of about 270 km (GRACE: 0.84)**. It also sees differences inside a GRACE cell that GRACE cannot see (0.02 → 0.33).

A second use: a well that is **no longer measured** can be continued from its own history, weather and other wells with a median correlation of **0.94**
(ten years, 2013–2022, never used in training).

![Two uses](figures/f8_two_uses.png)

**[Interactive map](https://ayouboihi.github.io/grace-downscaling-germany/):** monthly groundwater level at 0.1° (about 10 km), February 2003 – December 2022. It uses the simpler boosted-tree model plus the wells, not the LSTM.

![Maps](figures/f7_maps.png)

## Part 1: a downscaling that learns from wells

Target: the monthly level of each well, scaled with its own mean and spread. Training ends in 2012, the test runs from 2013 to 2022, and
the test wells lie in 2° × 2° blocks whose wells were all left out of training. Each test well's own mean and spread up to 2012 are used
to scale it, so the test is about ups and downs, not about the absolute level.

**Final models** (3,150 wells, 93 test months, every well predicted by a model that never saw its block):

| | one well | wells with r > 0.8 | inside a 1° cell | 1° areas | 3° areas | Germany |
|---|---:|---:|---:|---:|---:|---:|
| GRACE alone (COST-G) | 0.65 | 17 % | 0.02 | 0.82 | 0.84 | 0.90 |
| boosted trees, all inputs | 0.76 | 36 % | 0.25 | 0.90 | 0.94 | 0.96 |
| LSTM, weather and attributes only | 0.77 | 43 % | 0.33 | 0.91 | 0.94 | 0.95 |
| **LSTM, all inputs** | **0.80** | **48 %** | **0.33** | **0.92** | **0.95** | **0.97** |
| LSTM + wells of other regions, same month | 0.81 | 53 % | 0.33 | – | – | – |

- **Gain of the LSTM over GRACE:** +0.122 per well (median; 95 % interval 0.109 to 0.139), better at 85 % of wells.
- **Satellites and ERA5-Land add a little:** +0.015 (0.005 to 0.022) for the LSTM. Most of the skill comes from weather and well attributes.
- The last row also uses measurements from wells outside the hidden 2° block, so its area averages would partly check wells against wells; they are left out.
- The size of the error is less good than the timing: median NSE is 0.40 for the LSTM. High and low phases are right more often than their exact depth.

**What each input adds** (boosted trees):

![What each input adds](figures/f5_supervised_gain.png)

| | median r | inside a 1° cell |
|---|---:|---:|
| Li & Kusche alone (0.25°) | 0.69 | 0.07 |
| local weather (1–60 months) | 0.70 | 0.16 |
| + aquifer, soil, terrain, land use | 0.72 | 0.25 |
| + GRACE | 0.74 | 0.25 |
| + all satellite products and ERA5-Land | 0.76 | 0.25 |

### What the literature suggested, and what helped

| Idea | Source | Result here |
|---|---|---|
| Global LSTM with site attributes | Heudorfer et al. 2024; Ohmer & Liesch 2026 | **helps:** 0.755 → 0.795 |
| Wells of other regions as donors | Haaf et al. 2023 | **helps:** 0.755 → 0.774 (trees), 0.795 → 0.809 (LSTM) |
| Longer memory, up to 132 months | Ebeling et al. 2025 | no gain (0.750) |
| Response time predicted from depth and aquifer | Bloomfield & Marchant 2013; Kumar et al. 2016 | no gain (0.753) |

Settings were fixed in advance, but the ideas were compared on the test data, so the best score may be slightly optimistic.
Ebeling et al. (2025) find that weather explains about half of the head variations in Germany, so r well above 0.8 at a single unmonitored place is hard to expect.

### Continuing a well that is no longer measured

Each well gets its own ridge regression, fitted up to 2012 on weather, satellites and up to 40 other wells. From 2013 on its own values are hidden.

| | median r | wells with r ≥ 0.9 | wells with r ≥ 0.95 |
|---|---:|---:|---:|
| weather + satellites | 0.85 | 27 % | 5 % |
| + wells at least 20 km away | 0.91 | 53 % | 22 % |
| + wells at least 5 km away | 0.93 | 61 % | 34 % |
| **+ wells at least 0.5 km away** | **0.94** | **69 %** | **47 %** |
| for comparison: best single other well (≥ 0.5 km) | 0.92 | 56 % | |

- **Satellites do not matter here:** without them the result is the same (0.94, and 0.91 from 20 km). Other wells carry the information.
- Months that the data set filled in from neighbouring wells were removed; counting only fully measured months gives the same result (0.944).
- Check against a published benchmark on the same data: single-well networks reach a median NSE of 0.49 (weekly, Ohmer & Liesch 2026); weather + satellites give 0.50 here (monthly).

### How large must an area be? (model of the map)

![Skill by scale](figures/f6_skill_by_scale.png)

The same comparison with wells averaged over areas (model on the 0.1° grid without aquifer data, 104 test months):

| median r | one well | 1° (~90 km) | 3° (~270 km) | Germany |
|---|---:|---:|---:|---:|
| GRACE (COST-G) | 0.64 | 0.79 | 0.82 | 0.90 |
| Li & Kusche | 0.68 | 0.82 | 0.84 | **0.94** |
| model, weather + satellites | **0.70** | **0.84** | **0.89** | 0.92 |

For Germany as a whole this simpler model is no better than Li & Kusche alone, and the values rest on one series
(95 % interval 0.86 to 0.96, Li & Kusche 0.88 to 0.96). The months differ from the table above, so the two tables cannot be compared directly.

### The map: model plus wells

The map adds the wells back: the difference between wells and model is spread by kriging (range 24 km). Test on 2013–2022 with all wells closer than a given distance hidden:

| nearest well used | 0.5 km | 5 km | 10 km | 20 km | 40 km | 80 km |
|---|---:|---:|---:|---:|---:|---:|
| **map (model + wells)** | 0.884 | **0.839** | **0.815** | 0.788 | 0.756 | 0.716 |
| wells only, kriging | 0.872 | 0.835 | 0.812 | **0.791** | **0.766** | **0.733** |
| wells only, inverse distance | **0.887** | 0.833 | 0.803 | 0.777 | 0.750 | 0.712 |

- **Where wells are close, the wells do the work.** The model adds at most 0.007 per well (median) over kriging, nothing from 10 km on, and at 80 km the wells alone are slightly better (0.019).
  In a country with this many wells, satellites hardly improve a map; their value is in regions without wells.
- **Error:** half of the map has a well within about 10 km. The typical (median) error is 0.54 to 0.83 standard deviations,
  measured in the same test and shown on the map. Read regions, not single squares.
- **Odd wells are capped:** a well can pull the map by at most 3 standard deviations. One well in northern Bavaria rises by 32, probably not because of weather.
- September 2017 to December 2018 are missing (gap between GRACE and GRACE-FO). Gaps of up to two months are interpolated.

## Part 2: the usual recipe does not help

Here the model learns GRACE itself from ERA5-Land at 1°, runs at 0.1°, and wells are used only for checking.

![Correlation with wells](figures/f1_correlation_with_wells.png)

| | |
|---|---|
| **Downscaled vs. 1° GRACE at the wells** | median change in correlation **−0.006** (95 % interval −0.009 to −0.003), better at 37 % of wells. Without the exact mass offset it is −0.003 (−0.008 to +0.001): no difference. |
| **Within one 1° cell** (55 cells with ≥ 5 wells) | does the product know how a well deviates from the cell's average? Median r **0.03**, close to zero. |
| **Guessing a hidden GRACE cell** | plain interpolation is off by **0.25 cm**, the downscaling chain by **1.14 cm**. With a whole 3° block hidden: 0.68 against 1.50 cm. |
| ERA5-Land soil water alone, no GRACE | matches the wells about as well as the GRACE cell (r 0.60 monthly). |
| **"Groundwater" = GRACE − ERA5-Land soil water − snow** | correlates **negatively** with the wells (r −0.25). ERA5-Land soil water and snow swing more than GRACE's total storage (standard deviation 8.0 vs 6.3 cm; larger at 91 % of wells), so the subtraction leaves mostly "minus soil". |
| **GLDAS-2.2 groundwater** | does not have this problem (r 0.59): storage and soil water come from one model that also assimilates GRACE. |
| Trends 2003–2022 | GRACE loses most water in the south (−6.8 cm per decade south of 48.5° N, −3.8 north of 52.5° N). The wells show the opposite: −2 cm per decade in the south, −13 in the north. Li & Kusche and GLDAS inherit the GRACE pattern. |
| Model check at the GRACE scale | R² 0.65 on unseen regions, but **−0.34 on the unseen years 2019–2026**: the model misses part of the storage loss GRACE shows after 2018. ERA5-Land has no groundwater, which is a likely reason. |

![Trends](figures/f2_trends_grace_vs_wells.png)

### Two published products at the same wells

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
| this project, 0.1° | 0.588 | 0.547 | 0.625 |
| ERA5-Land soil water, no GRACE | 0.593 | 0.594 | 0.609 |

- **Li & Kusche is the best GRACE product here**, but not because of the detail: averaged to 3°, it still scores higher than the
  COST-G cell. The advantage comes with the JPL mascon solution or their model, not with the 0.25° grid.
- **Its detail helps a little against 3°:** +0.005 (95 % interval +0.003 to +0.012), better at 58 % of wells. Against 1°: 0.000.
- **The GLDAS detail does not help:** −0.003 against 1°, and for annual means it is slightly worse than its own 3° average (−0.009).
- **Inside 3° blocks** both carry some local signal (r 0.15 and 0.13), about the same as ERA5-Land soil water alone (r 0.17).
- The original JPL mascon grid was not tested; the 3° average of the downscaled product stands in for it.

## Method of part 2

1. **Data**
   - GRACE / GRACE-FO terrestrial water storage, COST-G GravIS RL02 (GFZ), 1° grid, April 2002 – July 2026.
   - ERA5-Land monthly means, 0.1°: precipitation, evaporation, potential evaporation, runoff, temperature,
     snow and soil water in four layers (0–289 cm), 2001–2026, Central Europe (2–20° E, 44–57° N).
     Precipitation, evaporation and runoff of September 2022 to February 2024 come from another ERA5-Land product, see *Correction*.
   - 3,207 groundwater wells with weekly levels 1991–2022 from all federal states (GEMS-GER, Ohmer et al. 2026),
     averaged to months. **In part 2 the wells are never used for training or tuning**; the model settings were fixed in advance.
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

## Correction (23 December 2026)

In the ERA5-Land monthly means, all summed variables are wrong from September 2022 to February 2024
([known ECMWF issue](https://forum.ecmwf.int/t/issue-affecting-era5-land-monthly-averaged-reanalysis-for-the-period-september-2022-to-february-2024/2370)):
over the area used here the files hold about half of the real precipitation, evaporation and runoff. The first version of this project used them.
They are now replaced as ECMWF advises, with the monthly means by hour of day at 00:00. In the good months before and after (August 2022, March 2024) both products are identical.

- **Not affected:** the LSTM, the tables "Final models" and "What each input adds", and the continued wells. They take rain and evaporation from the data set of the wells, and only soil water from ERA5-Land.
- **Recomputed:** the map and its model, and part 2. Scores change by 0.01 or less at the wells and no conclusion changes. In the map only September to December 2022 differ, by 0.1 standard deviations on average (at most 0.8).

## Limits

- Part 1 has one split into regions and one split into years, with model settings fixed in advance.
- The map uses only inputs that exist on the whole grid, so it does not contain the well and aquifer data of the LSTM.
- In part 2, three products were tested: one common recipe (gradient boosting + residual correction) and two published ones.
  The result holds for Germany; regions with strong local pumping may differ.
- Wells measure the water level at one point; GRACE and ERA5-Land are area averages. Correlation ignores the storage coefficient.
- ERA5-Land has no groundwater and no human water use (pumping, irrigation, mining drainage).

## Run it

```bash
./run.sh scripts/01_era5land.py      # ERA5-Land download (needs a free CDS key in ~/.cdsapirc), ~5 MB a year
./run.sh scripts/01b_era5land_fix.py # correct values for Sept 2022 to Feb 2024, 4 MB
./run.sh scripts/02_inputs.py        # GRACE subset + monthly wells (from the groundwater-drought-germany project)
./run.sh scripts/03_downscale.py     # model, 0.1° fields, checks at the GRACE scale
./run.sh scripts/03b_withheld.py     # hidden-cell test against plain interpolation
./run.sh scripts/04_validate.py      # scores at the wells
./run.sh scripts/07_gldas.py <project>   # GLDAS-2.2 from Google Earth Engine (needs a registered project)
./run.sh scripts/06_published_product.py JPL_mascon_downscaled-v2.0.nc   # Li & Kusche product, 2 GB, Zenodo 17265162
./run.sh scripts/05_figures.py
# part 1: learning from wells
./run.sh scripts/08_supervised.py    # what each input adds, unseen regions and years
./run.sh scripts/09_cv.py weather    # also: grace, satellites. Model on the grid inputs, blocks hidden
./run.sh scripts/10_kriging.py       # add the wells back, test by distance
./run.sh scripts/11_scale.py         # skill by area size
./run.sh scripts/12_map.py           # monthly maps and measured error -> docs/data
./run.sh scripts/13_significance.py  # bootstrap intervals
./run.sh scripts/14_figures_wells.py
./run.sh scripts/15_methods.py base  # also: memory, matched, donors
./run.sh scripts/16_lstm.py prep     # then: ENV=torchenv ./run.sh scripts/16_lstm.py sat 0   (nosat|sat|don, seeds 0 and 1)
./run.sh scripts/17_continue_wells.py main   # also: nosat
./run.sh scripts/18_final_scores.py
```
The well data (GEMS-GER) are not redistributed here; get them from the original source.

## Sources

- Boergens, E., Dobslaw, H., Dill, R. (2026): COST-G GravIS RL02 Level-3 TWS. GFZ. doi:10.5880/COST-G.GRAVIS_02_L3_TWS
- Muñoz-Sabater, J. et al. (2021): ERA5-Land. Earth System Science Data 13, 4349–4383. Copernicus Climate Change Service.
- Ohmer, M. et al. (2026): GEMS-GER, groundwater levels and features for Germany.
- Pascal, C. et al. (2022): Evaluating downscaling methods of GRACE data: a case study over a fractured crystalline aquifer in southern India. HESS 26, 4169–4186.
- Khadiri, Y. et al. (2026): Machine learning-based downscaling of GLDAS-derived groundwater storage in semi-arid regions. Sustainability 18, 13097.
- Bloomfield, J., Marchant, B. (2013): Analysis of groundwater drought building on the standardised precipitation index approach. HESS 17, 4769–4787.
- Ebeling, P. et al. (2025): groundwater head responses to meteorological variability across Germany. HESS 29, 2925.
- Haaf, E. et al. (2023): Data-driven estimation of groundwater level time-series at unmonitored sites using comparative regional analysis. Water Resources Research.
- Heudorfer, B. et al. (2024): global LSTM models with static attributes for groundwater levels, cited after Ohmer & Liesch (2026).
- Kumar, R. et al. (2016): Multiscale evaluation of the Standardized Precipitation Index as a groundwater drought indicator. HESS 20, 1117–1131.
- Ohmer, M., Liesch, T. (2026): Never train a deep learning model on a single well? HESS 30, 2373–2394.
- Li, B. et al. (2019): Global GRACE data assimilation for groundwater and drought monitoring. Water Resources Research 55, 7564–7586 (GLDAS-2.2).
- Li, F., Kusche, J. (2026): Reproducing GRACE total water storage change at finer spatial scales. GRL 53, e2025GL119881. Data: doi:10.5281/zenodo.17265162 (CC BY 4.0).

Ayoub Oihi · [ayouboihi.com](https://ayouboihi.com) · MIT licence
