# Dual hurdle beta model for advice utilization

R and Stan code for fitting the dual hurdle beta model of weight of advice (WOA) described in

> Himmelstein, M. (2022). Decline, adopt or compromise? A dual hurdle model for advice utilization. *Journal of Mathematical Psychology, 110*, 102695. https://doi.org/10.1016/j.jmp.2022.102695

The model treats each revision as a two-stage decision. In the first stage the judge **declines** advice (WOA = 0), **adopts** it (WOA = 1), or **compromises** (0 < WOA < 1). If they compromise, the second stage models how far they move with a beta regression. The code lets you put any set of predictors, interactions and person-level moderators into each stage. It builds the "toy" prediction grids used for the paper's figures and draws those figures.

Models are fitted with [Stan](https://mc-stan.org) through [cmdstanr](https://mc-stan.org/cmdstanr/).

---

## Files

| File | What it is |
|---|---|
| `dual_hurdle.stan` | The Stan model. One file covers every predictor set; you never edit it to change predictors. |
| `dual_hurdle_helpers.R` | R functions for data preparation, fitting, predictions, plots and diagnostics (all start with `dh_`). |
| `example_simulated.R` | The full workflow on simulated data. Run this first to check your setup. |
| `analysis1.R` | Study 1 analysis: distance, distance², information condition and their interactions. |
| `analysis1_moderators.R` | Study 1 with two person-level moderators (algorithm predisposition, experience) of distance and distance². |

Keep `dual_hurdle.stan` and `dual_hurdle_helpers.R` in the same folder as your analysis script, or pass `stan_file =` to `dh_fit()`.

---

## Installation

You need R (≥ 4.1), a C++ toolchain, cmdstanr and CmdStan.

```r
install.packages("cmdstanr", repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
install.packages(c("posterior", "ggplot2", "bayesplot", "loo"))

cmdstanr::check_cmdstan_toolchain(fix = TRUE)   # installs / checks the C++ toolchain
cmdstanr::install_cmdstan(cores = 2)            # downloads and builds CmdStan (one time)
```

On Windows, `check_cmdstan_toolchain(fix = TRUE)` sets up RTools. If installation fails, see the [cmdstanr getting-started guide](https://mc-stan.org/cmdstanr/articles/cmdstanr.html).

The first `dh_fit()` compiles the model, which takes a minute or two. The executable is cached next to `dual_hurdle.stan` and is rebuilt only when the `.stan` file changes.

---

## Quick start

```r
library(cmdstanr); library(ggplot2)
options(mc.cores = parallel::detectCores())
source("dual_hurdle_helpers.R")

dd   <- dh_data(dat, woa = "WOA", id = "participant",
                formula = ~ Condition * (Distance_c + I(Distance_c^2)),
                random  = ~ 1 + Distance_c)
toy  <- dh_toy(dd, vary = c("Condition", "Distance_c"))   # grid for predictions
res  <- dh_fit(dd, toy = toy, seed = 1)                   # compile (first time) + sample
dh_save(res, "fit.rds")                                   # see "Saving fits"

dh_diagnose(res)                                          # check the sampler first
dh_coefs(res)                                             # coefficients
pred <- dh_predict(res)                                   # conditional predictions
dh_plot(pred, "P_decline", x = "Distance_c", fill = "Condition")
dh_plot(pred, "woa",       x = "Condition",  fill = "Distance_c")
```

---

## The model and its notation

Stage 1 is a three-category multinomial logit with **compromise as the reference category**. Stage 2 is a beta regression on the compromise cases only.

| Paper (Eqs. 2–6) | Meaning | Code / output name | Link |
|---|---|---|---|
| η₁ = P(decline) | WOA = 0 | `P_decline`, coefficients `beta_1` | logit vs. compromise |
| η₂ = P(adopt) | WOA = 1 | `P_adopt`, coefficients `beta_2` | logit vs. compromise |
| 1 − η₁ − η₂ | 0 < WOA < 1 | `P_compr` | — |
| μ | mean WOA given compromise | `mu`, coefficients `beta_3` | logit |
| φ | precision of the beta | `phi`, coefficients `beta_4` | log |
| E(y) = P_adopt + μ·P_compr (Eq. 6) | expected WOA | `ewoa` | — |
| — | one posterior predictive WOA draw | `woa` (and its category `cat`: 1 decline, 2 adopt, 3 compromise) | — |

The four linear predictors are called the **submodels** `decline`, `adopt`, `mu` and `phi`. By default all four use the same predictors, but each can have its own.

How WOA values become categories: values within `tol` (default 1e-8) of 0 are decline, values within `tol` of 1 are adopt, and everything else is compromise. `dh_data()` prints the counts.

### Priors

All defaults follow the paper and can be changed in `dh_data()`:

- Intercepts: N(0, 3) (`prior_sd_intercept`).
- Coefficients: N(0, 3) on the **standardized** scale (`prior_sd_b`). Continuous predictors are centred and divided by their SD inside Stan, and 0/1 dummies are only centred. A prior SD of 3 therefore means "per SD" for continuous predictors and "per unit" for dummies, which matches the old `3` versus `3/sd` priors.
- Group-level SDs: half-Student-t(3, 0, 2.5) (`prior_scale_sd`).
- Group-level correlations: LKJ(1) (`prior_lkj`).

`prior_sd_intercept` and `prior_sd_b` take one value or four (in the order decline, adopt, mu, phi).

### Numerical safeguards

- Predictors are standardized inside Stan and back-transformed afterwards, so `beta_1` to `beta_4` are on the **raw** predictor scale.
- The beta shape parameters are built on the log scale, so they cannot round to exactly 0 or infinity.
- Together these make restricted starting values (`init_r = .2` in older scripts) unnecessary.

---

## Workflow in detail

### 1. Prepare the data: `dh_data()`

```r
dist_mean <- mean(data$AbsDiff_InEst_minus_Alg, na.rm = TRUE)
data$Distance_c <- data$AbsDiff_InEst_minus_Alg - dist_mean

dd <- dh_data(data, woa = "WoA_truncated", id = "GP_ID",
              formula = ~ Information_condition * (Distance_c + I(Distance_c^2)),
              random  = ~ 1 + Distance_c + I(Distance_c^2),
              orig    = list(Distance_c = dist_mean))
```

| Argument | Purpose |
|---|---|
| `woa` | Name of the WOA column. Values must lie in [0, 1]; use `truncate = TRUE` to clip values outside it. |
| `id` | Participant (grouping) column. |
| `formula` | Predictors for all four submodels. Interactions (`*`, `:`), `I(x^2)`, `log(x)` and factors all work. |
| `decline`, `adopt`, `mu`, `phi` | Override `formula` for one submodel, e.g. `adopt = ~ 1` for an intercept-only adopt submodel. |
| `random` | Participant-level terms. `~ 1` (default) gives random intercepts, `~ 1 + x` adds a random slope, and `NULL` gives none. Random effects are correlated within a submodel and independent across submodels. |
| `random_by` | Limit the random terms of a submodel, e.g. `list(adopt = ~ 1, phi = ~ 0)`. |
| `extra_groups` | Further grouping factors with random intercepts, e.g. `"item"`. |
| `person_vars` | Person-level variables. Detected automatically (constant within `id`) when left `NULL`. |
| `orig` | How centred or standardized predictors map back to their original scale, so grids, plot labels and summaries can use original units (see below). |

Rows with missing values in any variable used are dropped, with a message.

**Formulas: things to know**

- **Centre a variable before squaring it.** `x` and `x^2` are highly correlated when `x` is far from zero, which makes the sampler slow (max-treedepth warnings). Create a centred copy in the data first, e.g. `dat$Distance_c <- dat$Distance - mean(dat$Distance)`, and use `Distance_c + I(Distance_c^2)`. It is the same model.
- **Do data-dependent transformations in the data, not the formula.** Use `I(x^2)` and `log(x)` in formulas freely. Compute centred or standardized variables as new columns before calling `dh_data()`.
- **Factors** use R's default treatment contrasts. Every level appears in the toy grid.

**Showing transformed predictors on their original scale.** Tell `dh_data()` how to undo the transformation with `orig`; original = model value × scale + center.

```r
orig = list(Distance_c = dist_mean)                          # centred: give the mean
orig = list(Distance_z = c(center = dist_mean, scale = dist_sd))   # z-scored: mean and SD
```

The model itself is unaffected. `orig` changes only how values are entered and shown:

- `dh_toy(..., at_orig = list(Distance_c = c(5, 25, 45)))` takes grid values in original units.
- Plot labels, `dh_summary()` and `dh_contrast()` show original values, including on the default ±1 SD grid (e.g. `-1 SD (14.2)`).
- The grid and `dh_predict()` output get a numeric column `Distance_c.orig` for custom plots.

`dh_coefs()` still reports coefficients for the variable as it entered the model (e.g. per unit of centred distance).

**Person-level moderators** (for example Confidence, Algorithm_predisposition or Experience) go in `formula` like any other predictor, including in interactions:

```r
formula = ~ Information_condition * (Confidence + Algorithm_predisposition + Experience) +
            Distance_c + I(Distance_c^2)
```

They are detected automatically. Their toy-grid mean and SD are computed across **persons**, not trials. They cannot have random slopes, and `dh_data()` stops with an explanation if you try.

### 2. Build a prediction grid: `dh_toy()`

The "toy dataset" from the paper is a grid of predictor values at which predictions are made.

```r
toy <- dh_toy(dd, vary = c("Information_condition", "Confidence"))
```

- **Continuous** variables in `vary` take the mean −1 SD, the mean and the mean +1 SD (change with `sd_levels`).
- **Factors, logicals and 0/1 variables** take every level.
- Variables **not** in `vary` are held at their mean (numeric) or first level (factor). A message lists them.
- `at` sets values yourself, on the model scale. Names on the values become the plot labels.
- `at_orig` sets values on the original scale of a variable listed in `orig`:

```r
dist_vals <- c(5, 15, 25, 35, 45, 55)
toy <- dh_toy(dd, vary = c("Information_condition", "Distance_c"),
              at_orig = list(Distance_c = dist_vals))
```

- Labels show `digits = 3` significant digits by default.

The grid is capped at `max_rows = 1000` rows to stop accidental huge grids.

### 3. Fit: `dh_fit()`

```r
res <- dh_fit(dd, toy = toy, seed = 6453,
              chains = 4, iter_warmup = 1000, iter_sampling = 1000,
              adapt_delta = 0.95, max_treedepth = 12)
```

| Argument | Default | Notes |
|---|---|---|
| `toy` | `NULL` | A grid to compute predictions for during sampling. Optional: `dh_predict()` can use any grid later. |
| `chains`, `parallel_chains` | 4, `getOption("mc.cores")` | Chains run in parallel. |
| `iter_warmup`, `iter_sampling` | 1000, 1000 | Per chain. The paper used 1000 warmup and 1500 to 5000 sampling draws. |
| `adapt_delta`, `max_treedepth` | 0.8, 10 | Raise them if you see divergences or treedepth warnings. |
| `init` | `NULL` | cmdstanr's default random inits. A number such as `0.5` narrows them. |
| `ppc` | `TRUE` | Stores `y_rep` and `log_lik` for `dh_ppc()` and `loo`. Set to `FALSE` to save memory on large data. |
| `prior_only` | `FALSE` | Samples from the prior (prior predictive checks). |
| `output_dir` | temporary folder | Where CmdStan writes its CSV files. |
| `...` | | Passed to cmdstanr's `$sample()`, e.g. `refresh = 500`, or `show_exceptions = FALSE` to hide informational rejection messages (see Troubleshooting). |

Older rstan-style calls (`iter = 2000, control = list(adapt_delta = .95)`) are also accepted and translated. Here `iter` includes warmup, as in rstan.

### 4. Save and reload fits: `dh_save()` / `dh_load()`

cmdstanr keeps the draws in CSV files in a temporary folder and reads them into R only when needed. A plain `saveRDS()` on a fresh fit can therefore save an object whose draws are gone after you restart R. Always use:

```r
dh_save(res, "study1_fit.rds")
res <- dh_load("study1_fit.rds")
```

`dh_save()` reads all draws and diagnostics into memory first, like cmdstanr's `$save_object()`. A reloaded fit works with every `dh_` function, including `dh_predict()` with a new grid.

### 5. Check the sampler before anything else

```r
dh_diagnose(res)     # per chain: divergences, treedepth hits, step size, E-BFMI, mean lp__
                     # plus the parameters with the highest Rhat / lowest ESS
```

Look for Rhat < 1.01, bulk and tail ESS of a few hundred or more, and no divergences. If one chain differs from the rest in every column, it is stuck (see Troubleshooting).

### 6. Coefficients: `dh_coefs()`

```r
dh_coefs(res)
```

This gives the posterior mean, SD, 2.5/50/97.5% quantiles, Rhat and bulk/tail ESS for `beta_1` to `beta_4`, on the raw predictor scale. Element `(Intercept)` is the linear predictor when every predictor is 0. Decline and adopt coefficients are log-odds **relative to compromise**.

### 7. Conditional predictions: `dh_predict()`

```r
pred  <- dh_predict(res)              # grid given to dh_fit()
pred2 <- dh_predict(res, other_toy)   # any other grid, without refitting
```

With a new grid, only the model's generated-quantities block is re-run, through cmdstanr's `$generate_quantities()`. That takes seconds. The result is a long data frame with one row per posterior draw × grid row. It contains `P_decline`, `P_adopt`, `P_compr`, `mu`, `phi`, `ewoa`, `woa`, `cat` and the grid variables. Predictions are **population-level** (random effects set to 0), as in the paper.

`dh_predict()` stops if the grid was built from a different model. It also prints which variables a stored grid varied, so a stale grid is easy to spot.

### 8. Plots

```r
dh_plot(pred, what, x, fill = NULL, facet = NULL, ...)
```

- `what`: `"P_decline"`, `"P_adopt"`, `"P_compr"`, `"mu"`, `"phi"`, `"ewoa"` or `"woa"`.
- `x`: variable on the x axis. `fill`: variable shown as coloured, dodged violins, which may be the same as `x`.
- `facet`: one or more further variables as separate panels, for three-way interactions. `facet_ncol` sets the number of panel columns. For a rows × columns layout use `facet_rows` / `facet_cols` instead.
- Varied variables you do not map are **averaged over** within each posterior draw (equal weight per level). A message names them.
- `xlab`, `fill_lab`, `ylab` set the titles. `base_size` sets the text size (default 20, matching the paper's figures).
- For `what = "woa"`, the points mark posterior predictive means. **Circles** are the mean of compromise draws only, as in the paper's Figs 4, 6 and 8. **Triangles** are the mean of all draws including 0s and 1s. Use `means = "compromise"` or `"full"` to show one.

Points on the other plots are posterior means.

```r
# P(decline) by distance, averaged over condition (x and fill the same variable)
dh_plot(pred, "P_decline", x = "Distance_c", fill = "Distance_c", xlab = "Distance", fill_lab = "Distance")

# full WOA distribution by condition and distance
dh_plot(pred, "woa", x = "Information_condition", fill = "Distance_c", fill_lab = "Distance")

# three-way interaction: one panel per Confidence level
dh_plot(pred, "P_decline", x = "Distance_c", fill = "Information_condition", facet = "Confidence")

# all four (decline, adopt, compromise, woa) at once, as a named list
p <- dh_plot_all(pred, x = "Information_condition", fill = "Distance_c")
p$decline; p$woa
```

Other plots:

- `dh_ppc(res)`: posterior predictive density overlay (paper Fig. 2).
- `dh_plot_persons(res)`: participant-level decline / adopt / compromise probabilities at average predictor values (paper Fig. 15). The numbers come from `dh_person_probs(res)`.

All plots are ggplot objects, so you can add to them and save them with `ggsave()`.

### 9. Numerical summaries and contrasts

```r
dh_summary(pred, c("P_decline", "P_adopt", "ewoa"), by = "Distance_c")
dh_contrast(pred, "Information_condition", from = 0, to = 1, what = "ewoa", by = "Distance_c")
```

`dh_summary()` gives the posterior mean, median and 95% interval for each cell of `by`. `dh_contrast()` gives the posterior distribution of the difference `to − from`, with its median, 95% interval and `p_gt0`, the posterior probability that the difference is positive. Values can be factor levels, numbers, or plot labels such as `"+1 SD"` or `"25"`.

### 10. Model comparison

```r
ll <- dh_log_lik(res)
loo::loo(ll, r_eff = loo::relative_eff(exp(dh_log_lik(res, array = TRUE))))
```

---

## Troubleshooting

**"Informational Message: The current Metropolis proposal is about to be rejected…"** You may see many of these early in a run, often naming `lkj_corr_cholesky_lpdf` ("Random variable[2] is 0, but must be positive"). They are **not errors**, and sampling continues. Early in warmup the sampler tries very large steps while it tunes itself. Some land where a random-effect correlation rounds to exactly ±1, and Stan rejects them. cmdstanr prints every one of these messages. rstan usually hid them when chains ran in parallel, so earlier fits may have had them too without showing them.

What to do:

1. Let the fit finish and run `dh_diagnose(res)`. If there are no divergences, Rhat is below 1.01 and ESS is adequate, the messages were warmup noise and can be ignored.
2. If they continue into sampling, or come with divergences, a random-effect correlation is genuinely being pushed toward ±1. Simplify the random effects of the affected submodel (`random_by`, usually for `adopt`) or use `prior_lkj = 2`. To find the submodel, look for diagonal elements of `L_1` near 0 (first index = submodel: 1 decline, 2 adopt, 3 mu, 4 phi):

```r
L <- as.data.frame(res$fit$summary("L_1", "mean", ~ posterior::quantile2(.x, 0.05)))
L[grepl("^L_1\\[\\d,(\\d),\\1\\]$", L$variable, perl = TRUE) & L$q5 < 0.1, ]
```

3. Once you know they are harmless for a model, hide them with `show_exceptions = FALSE`:

```r
res <- dh_fit(dd, toy = toy, seed = 6453, adapt_delta = 0.95, show_exceptions = FALSE)
```

This hides only these informational messages. cmdstanr still reports divergences and max-treedepth hits at the end of sampling, and `dh_diagnose()` still shows everything. For a new model, leave the messages on for the first run so you can see whether they persist past warmup.

**Many divergent transitions, mostly in one chain.** One chain has got stuck, usually in a submodel with too many parameters for its data. Adoption is often rare (well under 10% of trials), so a large `adopt` submodel is the usual culprit. Run `dh_diagnose(res)` and `dh_div_params(res)`. If `adopt:` terms and `sd_1[2,*]` top the list, simplify the adopt submodel:

```r
dd <- dh_data(..., adopt = ~ 1, random_by = list(adopt = ~ 1))
```

Then add adopt predictors back one at a time.

**Max-treedepth warnings / slow sampling.** This usually comes from correlated predictors, most often an uncentred `x` and `x^2`. Centre the variable first (see the formulas section above). You can also raise `max_treedepth` to 12–15.

**A few divergences spread across chains.** Raise `adapt_delta` to 0.95 or 0.99. If they persist, look at pairs plots:

```r
dh_pairs(res, "intercepts")                 # a_std[1:4], divergences in red
dh_pairs(res, "sd_adopt")                   # group-level SDs of one submodel (log scale)
dh_pairs(res, c("a_std[2]", "adopt: Information_condition", "sd_1[2,1]"))
dh_funnel(res, "decline", term = 1, level = 1)   # funnel: log SD vs one participant's effect
```

**Sparse factor cells.** A factor with few people per level in some condition (for example a 5-level person-level rating) can cause the same problems in decline and μ. Enter it as numeric, merge levels, or drop the highest-order interaction.

**Speed.** Sampling time grows with the number of trials × random-effect terms. For exploration, use fewer iterations (e.g. 500 + 500) and `ppc = FALSE`. You can also try Stan's optimizing compiler:

```r
m   <- dh_model("dual_hurdle.stan", stanc_options = list("O1"))
res <- dh_fit(dd, toy = toy, model = m)
```

---

## Parameter names inside the Stan fit

Use these with `res$fit$draws()`, `res$fit$summary()` or `dh_pairs()`.

| Name | Meaning |
|---|---|
| `a_std[s]` | Intercept of submodel `s` (1 decline, 2 adopt, 3 mu, 4 phi) at the predictor means |
| `b_std[k]` | Standardized coefficients, stacked decline \| adopt \| mu \| phi |
| `beta_1` … `beta_4` | Raw-scale coefficients; element 1 is the intercept |
| `sd_1[s, m]` | SD of participant-level term `m` in submodel `s` |
| `L_1[s]`, `z_1[s, m, j]` | Cholesky factor of the correlations; standardized effects |
| `r_1[s, j, m]` | Participant `j`'s effect for term `m` in submodel `s` |
| `sd_x[s, g]`, `r_x` | SDs and effects of the extra grouping factors |
| `y_rep`, `log_lik` | Posterior predictive draws and pointwise log-likelihood (when `ppc = TRUE`) |
| `P_decline_new`, …, `woa_new` | Predictions for the toy grid |

---

## Changes from earlier versions of this code

- **rstan → cmdstanr.** `rstan::extract()` becomes `res$fit$draws()`, `rstan::gqs()` becomes `$generate_quantities()`, and `summary(fit)` becomes `res$fit$summary()`. The `dh_` functions handle this, so analysis scripts change little. Fits made with the rstan version cannot be read by this version; refit them.
- **Fit arguments** are now `iter_warmup`, `iter_sampling`, `adapt_delta` and `max_treedepth`. Old `iter` and `control` arguments still work.
- **Save fits with `dh_save()`**, not `saveRDS()` (see above).
- **Category coding** is 1 = decline, 2 = adopt, 3 = compromise (reference), matching the paper. The original `DAC_*.stan` scripts used a different order (1 = compromise, 2 = decline, 3 = adopt).
- **Random slopes** are on the standardized predictor scale, so their SDs are "per 1 SD of the predictor" and are not directly comparable with SDs from the original scripts.
- **`dh_plot()`** gained `xlab` / `fill_lab` / `ylab`, compromise and full means on WOA plots, and allows `fill` to equal `x`. **`dh_toy()`** uses names on `at` values as labels, and with `orig` (in `dh_data()`) and `at_orig` it works in original units.

---

## Citation

If you use this code, please cite:

Himmelstein, M. (2022). Decline, adopt or compromise? A dual hurdle model for advice utilization. *Journal of Mathematical Psychology, 110*, 102695. https://doi.org/10.1016/j.jmp.2022.102695
