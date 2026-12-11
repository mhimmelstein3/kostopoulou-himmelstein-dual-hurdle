# =============================================================================
# Helpers for the dual hurdle beta model (Himmelstein, 2022, JMP 110, 102695)
# cmdstanr version
#
# Workflow
#   dd   <- dh_data(data, woa = "WOA", id = "id", formula = ~ x1 * x2, ...)
#   toy  <- dh_toy(dd, vary = c("x1", "x2"))          # -1/0/+1 SD, all factor levels
#   res  <- dh_fit(dd, toy = toy)                     # compile (once) + sample
#   dh_save(res, "fit.rds")                           # res <- dh_load("fit.rds")
#   dh_diagnose(res); dh_coefs(res)
#   pred <- dh_predict(res)                           # long data frame of draws
#   dh_plot(pred, "P_decline", x = "x1", fill = "x2")
#   dh_summary(pred); dh_contrast(pred, "x1", from = 0, to = 1)
#
# Requires: cmdstanr (with CmdStan installed), posterior, ggplot2.
# Optional: bayesplot (dh_ppc, dh_pairs, dh_funnel).
# See README.md for a full description.
# =============================================================================

library(cmdstanr)
library(posterior)
library(ggplot2)

.submodels <- c("decline", "adopt", "mu", "phi")
.gq_vars <- c("P_decline_new", "P_adopt_new", "P_compr_new", "mu_new",
              "phi_new", "ewoa_new", "woa_new", "cat_new")

# ---- small utilities --------------------------------------------------------
`%||%` <- function(a, b) if (is.null(a)) b else a

.is_discrete <- function(v) {
  is.factor(v) || is.character(v) || is.logical(v) ||
    (is.numeric(v) && length(unique(v[!is.na(v)])) <= 2)
}

# cmdstanr writes length-1 R vectors as JSON scalars. Wrapping in array() keeps
# them as arrays so Stan's vector / array[] declarations always match.
.arr <- function(x) array(x, dim = length(x))

# plain numeric matrix [draws x n] of v[1], ..., v[n] from a cmdstanr draws object
.dh_mat <- function(draws, v, n) {
  m <- unclass(posterior::as_draws_matrix(draws))
  cols <- paste0(v, "[", seq_len(n), "]")
  if (length(miss <- setdiff(cols, colnames(m)))) stop("Missing draws for: ", paste(utils::head(miss, 3), collapse = ", "))
  m[, cols, drop = FALSE]
}

# which of `pars` exist in the fit with at least one element (zero-size ones are skipped)
.dh_vars <- function(res, pars) {
  cols <- res$fit$metadata()$variables
  if (is.null(cols)) return(pars)
  pars[vapply(pars, function(p) any(cols == p | startsWith(cols, paste0(p, "["))), logical(1))]
}

# Linear map between a model variable and its original scale:
#   original = model * scale + center
# `o` is a single number (= center), c(center, scale), or c(center = , scale = ).
.dh_lin <- function(o) {
  if (is.null(o)) return(NULL)
  if (!is.numeric(o) || !length(o) || length(o) > 2) stop("`orig` entries must be a number or c(center = , scale = ).")
  if (!is.null(names(o))) {
    center <- if ("center" %in% names(o)) o[["center"]] else 0
    scale <- if ("scale" %in% names(o)) o[["scale"]] else 1
  } else {
    center <- o[1]; scale <- if (length(o) == 2) o[2] else 1
  }
  list(to_orig = function(x) x * scale + center, to_model = function(v) (v - center) / scale)
}

# =============================================================================
# 1. Data preparation
# =============================================================================
#' @param data      data frame, one row per trial
#' @param woa       name of the weight-of-advice column (must lie in [0, 1])
#' @param id        name of the main grouping factor (participant)
#' @param formula   one-sided formula with the predictors used in ALL four
#'                  submodels (decline, adopt, mu, phi), e.g.
#'                  ~ Source * Confidence + Distance_c + I(Distance_c^2)
#' @param decline,adopt,mu,phi  optional one-sided formulas that override
#'                  `formula` for a single submodel (use ~ 1 for intercept-only)
#' @param random    one-sided formula for group-level terms on `id`
#'                  (default ~ 1 = random intercepts; NULL = none). Must include the
#'                  intercept. Only trial-level variables can have random slopes. Slope
#'                  predictors are centered and scaled, so slope SDs are per 1 SD.
#' @param random_by optional named list restricting which `random` terms each submodel
#'                  uses, e.g. list(adopt = ~ 1, phi = ~ 0): adopt gets a random intercept
#'                  only and phi gets none. Unlisted submodels use all terms.
#' @param extra_groups  character vector of additional grouping factors that get
#'                  random intercepts only (e.g., "item")
#' @param person_vars  variables measured at the person level. Detected
#'                  automatically if NULL (constant within `id`).
#' @param orig      named list describing how centered / standardized predictors map back to
#'                  their original scale, used for toy-grid values and plot labels:
#'                  original = model * scale + center. Give the center alone, e.g.
#'                  list(Distance_c = mean(dat$Distance)), or c(center = , scale = ) for a
#'                  z-scored variable, e.g. list(Distance_z = c(center = m, scale = s)).
#' @param truncate  if TRUE, WOA outside [0, 1] is set to 0 / 1 (with a message)
#' @param tol       WOA within tol of 0 / 1 counts as decline / adopt
#' @param prior_sd_intercept,prior_sd_b  SDs of the normal priors on the intercepts and
#'                  standardized coefficients (length 1 or 4, in submodel order)
#' @param prior_scale_sd  scale of the half-Student-t(3) prior on group-level SDs
#' @param prior_lkj LKJ shape for group-level correlations
dh_data <- function(data, woa, id, formula = ~ 1,
                    decline = NULL, adopt = NULL, mu = NULL, phi = NULL,
                    random = ~ 1, random_by = NULL, extra_groups = NULL, person_vars = NULL,
                    orig = list(), truncate = FALSE, tol = 1e-8,
                    prior_sd_intercept = 3, prior_sd_b = 3,
                    prior_scale_sd = 2.5, prior_lkj = 1) {
  data <- as.data.frame(data)
  fl <- list(decline = decline %||% formula, adopt = adopt %||% formula,
             mu = mu %||% formula, phi = phi %||% formula)
  fixed_vars <- unique(unlist(lapply(fl, all.vars)))
  random_vars <- if (is.null(random)) character() else all.vars(random)
  need <- unique(c(woa, id, extra_groups, fixed_vars, random_vars))
  miss <- setdiff(need, names(data))
  if (length(miss)) stop("Variables not found in data: ", paste(miss, collapse = ", "))
  if (length(bad <- setdiff(names(orig), fixed_vars)))
    stop("`orig` names are not predictors in the model: ", paste(bad, collapse = ", "))
  for (v in names(orig)) {
    .dh_lin(orig[[v]])                                    # validates the entry
    if (!is.numeric(data[[v]])) stop("`orig` is only for numeric predictors; '", v, "' is not numeric.")
  }

  # complete cases ------------------------------------------------------------
  keep <- stats::complete.cases(data[, need, drop = FALSE])
  if (any(!keep)) message(sum(!keep), " of ", nrow(data), " rows dropped (missing values).")
  data <- data[keep, , drop = FALSE]
  rownames(data) <- NULL
  N <- nrow(data)

  # response ------------------------------------------------------------------
  y <- as.numeric(data[[woa]])
  if (any(y < 0 | y > 1)) {
    if (!truncate) stop("WOA has values outside [0, 1]; set truncate = TRUE or fix upstream.")
    message(sum(y < 0 | y > 1), " WOA values outside [0, 1] truncated.")
    y <- pmin(pmax(y, 0), 1)
  }
  cat <- ifelse(y <= tol, 1L, ifelse(y >= 1 - tol, 2L, 3L))   # 1 decline, 2 adopt, 3 compromise
  message(sprintf("N = %d: decline %d (%.0f%%), adopt %d (%.0f%%), compromise %d (%.0f%%)",
                  N, sum(cat == 1), 100 * mean(cat == 1), sum(cat == 2), 100 * mean(cat == 2),
                  sum(cat == 3), 100 * mean(cat == 3)))
  y[cat == 1] <- 0; y[cat == 2] <- 1

  # grouping ------------------------------------------------------------------
  id_f <- factor(data[[id]])
  J_1 <- as.integer(id_f)

  if (is.null(person_vars)) {
    person_vars <- fixed_vars[vapply(fixed_vars, function(v) {
      all(tapply(data[[v]], id_f, function(z) length(unique(z)) == 1))
    }, logical(1))]
  }
  if (length(person_vars)) message("Person-level variables: ", paste(person_vars, collapse = ", "))

  # fixed-effect design matrices (one per submodel, stacked side by side) ------
  info <- list(); Xlist <- list(); K <- integer(4)
  for (s in seq_along(.submodels)) {
    mf <- stats::model.frame(fl[[s]], data, na.action = stats::na.pass)
    tt <- stats::terms(mf)
    Xs <- stats::model.matrix(tt, mf)
    Xs <- Xs[, colnames(Xs) != "(Intercept)", drop = FALSE]
    K[s] <- ncol(Xs)
    Xlist[[s]] <- Xs
    info[[s]] <- list(terms = tt, xlev = stats::.getXlevels(tt, mf),
                      contrasts = attr(stats::model.matrix(tt, mf), "contrasts"))
  }
  names(info) <- names(Xlist) <- .submodels
  X <- do.call(cbind, unname(Xlist))
  if (is.null(X)) X <- matrix(0, N, 0)
  x_center <- if (ncol(X)) unname(colMeans(X)) else numeric()
  x_scale <- if (ncol(X)) unname(apply(X, 2, function(v)
    if (length(unique(v)) <= 2) 1 else stats::sd(v))) else numeric()   # dummies stay unscaled
  if (any(x_scale == 0)) stop("A predictor has zero variance.")
  coef_names <- lapply(.submodels, function(s) c("(Intercept)", colnames(Xlist[[s]])))
  names(coef_names) <- .submodels
  X_flat <- unname(X)

  # group-level terms, main factor ---------------------------------------------
  if (is.null(random)) {
    Z_1 <- matrix(0, N, 0); z_names <- character(); N_1 <- 1L; J_1 <- rep(1L, N)
  } else {
    Z_1 <- stats::model.matrix(random, data)
    if (colnames(Z_1)[1] != "(Intercept)") stop("`random` must include the intercept (e.g. ~ 1 + x).")
    for (v in random_vars) {
      if (all(tapply(data[[v]], id_f, function(z) length(unique(z)) == 1)))
        stop("'", v, "' is constant within ", id, " (person-level), so it cannot have a random slope. ",
             "Keep it in `formula` but remove it from `random`.")
    }
    # center AND scale slope predictors (dummies are only centered), like the fixed effects.
    z_center <- c(0, colMeans(Z_1[, -1, drop = FALSE]))
    z_scale <- c(1, apply(Z_1[, -1, drop = FALSE], 2, function(v) if (length(unique(v)) <= 2) 1 else stats::sd(v)))
    Z_1 <- sweep(sweep(Z_1, 2, z_center), 2, z_scale, "/")
    z_names <- colnames(Z_1)
    N_1 <- nlevels(id_f)
  }
  re_mask <- matrix(1, 4, ncol(Z_1), dimnames = list(.submodels, z_names))
  if (!is.null(random_by)) {
    if (is.null(random)) stop("`random_by` needs `random`.")
    for (s in names(random_by)) {
      if (!s %in% .submodels) stop("random_by names must be among: ", paste(.submodels, collapse = ", "))
      keep_terms <- colnames(stats::model.matrix(random_by[[s]], data))
      if (length(bad <- setdiff(keep_terms, z_names)))
        stop("random_by$", s, " has terms not in `random`: ", paste(bad, collapse = ", "))
      re_mask[s, ] <- as.numeric(z_names %in% keep_terms)
    }
  }
  Z_1 <- unname(Z_1)

  # extra random-intercept factors -----------------------------------------------
  G_x <- length(extra_groups)
  J_x <- matrix(0L, N, G_x); N_x <- integer(G_x)
  for (g in seq_len(G_x)) {
    f <- factor(data[[extra_groups[g]]]); J_x[, g] <- as.integer(f); N_x[g] <- nlevels(f)
  }

  stan_data <- list(
    N = N, cat = .arr(as.integer(cat)), y = .arr(y),
    K = .arr(as.integer(K)), X = X_flat, x_center = .arr(x_center), x_scale = .arr(x_scale),
    N_1 = as.integer(N_1), M_1 = ncol(Z_1), J_1 = .arr(as.integer(J_1)), Z_1 = Z_1,
    re_mask = unname(re_mask),
    G_x = G_x, N_x = .arr(as.integer(N_x)), J_x = J_x,
    prior_sd_intercept = .arr(rep_len(prior_sd_intercept, 4)),
    prior_sd_b = .arr(rep_len(prior_sd_b, 4)),
    prior_scale_sd = prior_scale_sd, prior_lkj = prior_lkj,
    prior_only = 0L, calc_ppc = 1L, N_new = 0L, X_new = matrix(0, 0, sum(K)))
  structure(list(stan_data = stan_data, data = data, woa = woa, id = id,
                 id_levels = levels(id_f), formulas = fl, info = info,
                 fixed_vars = fixed_vars, person_vars = person_vars,
                 coef_names = coef_names, random_names = z_names, re_mask = re_mask,
                 extra_groups = extra_groups, orig = orig), class = "dh_data")
}

print.dh_data <- function(x, ...) {
  cat("Dual hurdle data:", x$stan_data$N, "trials,", x$stan_data$N_1, "levels of", x$id, "\n")
  for (s in .submodels) cat(sprintf("  %-8s ~ %s\n", s, paste(x$coef_names[[s]], collapse = " + ")))
  cat("  random   :", if (length(x$random_names)) paste(x$random_names, collapse = " + ") else "none",
      "| by", x$id,
      if (length(x$extra_groups)) paste("| intercepts for", paste(x$extra_groups, collapse = ", ")), "\n")
  if (length(x$orig)) cat("  original scale for:", paste(names(x$orig), collapse = ", "), "\n")
  invisible(x)
}

# =============================================================================
# 2. Toy data for conditional predictions
# =============================================================================
#' Build a grid of predictor values.
#'  - continuous predictors: mean + sd_levels * SD  (default -1, 0, +1 SD;
#'    person-level variables use the mean / SD across persons)
#'  - factors / characters / logicals / 0-1 variables: every level
#'  - variables not in `vary` are held at their mean (numeric) or first level (factor)
#' @param vary  predictors to vary (default: all predictors in the fixed-effect formulas)
#' @param at    named list of values ON THE MODEL SCALE, e.g. list(Distance_c = c(-20, 0, 20)).
#'              Variables named here are varied automatically. If the vector has names,
#'              they are used as plot labels.
#' @param at_orig  like `at`, but values ON THE ORIGINAL SCALE of a variable listed in
#'              `orig`, e.g. at_orig = list(Distance_c = c(5, 15, 25, 35, 45, 55)).
#' @param orig  original-scale mapping (see dh_data); defaults to the one given to dh_data().
#'              Labels of variables listed here show original-scale values, and the grid
#'              gets a numeric column <variable>.orig.
#' @param digits  significant digits in labels
dh_toy <- function(dd, vary = NULL, at = list(), at_orig = list(), orig = dd$orig %||% list(),
                   sd_levels = c(-1, 0, 1), max_rows = 1000, digits = 3) {
  d <- dd$data; vars <- dd$fixed_vars
  for (v in names(at_orig)) {                            # convert original-scale values to the model scale
    tr <- .dh_lin(orig[[v]])
    if (is.null(tr)) stop("at_orig$", v, " needs an `orig` entry for ", v, " (in dh_data() or dh_toy()).")
    if (v %in% names(at)) stop("Give '", v, "' in `at` or `at_orig`, not both.")
    ov <- at_orig[[v]]
    at[[v]] <- stats::setNames(tr$to_model(unname(ov)), names(ov) %||% format(ov, digits = digits))
  }
  vary <- unique(c(vary %||% vars, names(at)))
  if (length(bad <- setdiff(vary, vars))) stop("Not predictors in the model: ", paste(bad, collapse = ", "))
  vals <- list(); labs <- list(); held <- list()
  for (v in vars) {
    x <- d[[v]]
    tr <- .dh_lin(orig[[v]])
    shown <- function(z) format(if (is.null(tr)) z else tr$to_orig(z), digits = digits)
    if (v %in% dd$person_vars) x <- x[!duplicated(d[[dd$id]])]   # one value per person (keeps factor type)
    if (v %in% names(at)) {
      av <- at[[v]]
      vals[[v]] <- unname(av)
      labs[[v]] <- if (!is.null(names(av))) names(av) else shown(unname(av))
    } else if (v %in% vary && .is_discrete(x)) {
      lv <- if (is.factor(x)) levels(droplevels(x)) else if (is.logical(x)) c(FALSE, TRUE) else sort(unique(x))
      vals[[v]] <- lv; labs[[v]] <- if (is.null(tr) || !is.numeric(lv)) as.character(lv) else shown(lv)
    } else if (v %in% vary) {
      vals[[v]] <- mean(x) + sd_levels * stats::sd(x)
      labs[[v]] <- sprintf("%s (%s)", ifelse(sd_levels == 0, "Mean", sprintf("%+g SD", sd_levels)),
                           shown(vals[[v]]))
    } else {                                                                     # held constant
      hv <- if (is.numeric(x)) mean(x) else if (is.factor(x)) levels(x)[1] else if (is.logical(x)) FALSE else sort(unique(x))[1]
      vals[[v]] <- hv; held[[v]] <- hv
    }
  }
  n_rows <- prod(vapply(vals[vary], length, 1L))
  if (n_rows > max_rows) stop("Toy grid has ", n_rows, " rows (max_rows = ", max_rows,
                              "). Restrict `vary`, or pass fewer values via `at`.")
  grid <- expand.grid(vals, KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  for (v in vars) {                                       # restore original types / factor levels
    x <- d[[v]]
    if (is.factor(x)) grid[[v]] <- factor(grid[[v]], levels = levels(x))
    if (is.logical(x)) grid[[v]] <- as.logical(grid[[v]])
  }
  if (anyNA(grid[vars]))
    stop("Toy grid contains NA in: ", paste(names(which(vapply(grid[vars], anyNA, TRUE))), collapse = ", "),
         ". Check that values passed in `at` are valid levels.")
  for (v in vary) {                                       # labeled copies (v.f) for plotting
    grid[[paste0(v, ".f")]] <- factor(match(as.character(grid[[v]]), as.character(vals[[v]])),
                                      levels = seq_along(vals[[v]]), labels = labs[[v]])
  }
  for (v in intersect(names(orig), vars)) {               # numeric original-scale copies
    grid[[paste0(v, ".orig")]] <- .dh_lin(orig[[v]])$to_orig(grid[[v]])
  }
  grid$.row <- seq_len(nrow(grid))
  # design matrix: SAME terms / factor levels / contrasts as the fitted model
  X_new <- do.call(cbind, lapply(.submodels, function(s) {
    i <- dd$info[[s]]
    mf <- stats::model.frame(i$terms, grid, xlev = i$xlev, na.action = stats::na.fail)
    M <- stats::model.matrix(i$terms, mf, contrasts.arg = i$contrasts)
    M[, colnames(M) != "(Intercept)", drop = FALSE]
  }))
  if (is.null(X_new)) X_new <- matrix(0, nrow(grid), 0)
  if (ncol(X_new) != sum(dd$stan_data$K)) stop("Toy design matrix does not match the model.")
  if (length(held)) message("Held constant: ", paste(names(held), format(unlist(held), digits = 3), sep = " = ", collapse = ", "))
  message("Toy grid: ", nrow(grid), " rows (", paste(vary, collapse = " x "), ")")
  coef_id <- unlist(lapply(.submodels, function(s) paste0(s, ": ", dd$coef_names[[s]][-1])), use.names = FALSE)
  structure(list(grid = grid, X_new = unname(X_new), vary = vary, held = held, coef_id = coef_id), class = "dh_toy")
}

# stop if a toy grid was built for a different model than the one being fitted / predicted from
.dh_check_toy <- function(dd, toy) {
  id <- unlist(lapply(.submodels, function(s) paste0(s, ": ", dd$coef_names[[s]][-1])), use.names = FALSE)
  if (!identical(toy$coef_id, id))
    stop("This toy grid was built from a different model (different formula/terms) than the one used here. ",
         "Rebuild it with dh_toy(<dd of this model>, ...).")
}

# =============================================================================
# 3. Fitting
# =============================================================================
#' Compile the model (only if the executable is missing or older than the .stan file).
#' Extra arguments go to cmdstanr::cmdstan_model(), e.g. stanc_options = list("O1").
dh_model <- function(stan_file = "dual_hurdle.stan", ...) {
  if (!file.exists(stan_file)) stop("Stan file not found: ", stan_file,
                                    " (set stan_file = or setwd() to the folder that holds it).")
  cmdstanr::cmdstan_model(stan_file, ...)
}

#' Compile (if needed) and sample with cmdstanr. Default random inits work; no init_r needed.
#' @param toy  optional dh_toy object; predictions are then produced during sampling.
#'             (You can also call dh_predict() later with any toy grid.)
#' @param ppc  store log_lik and y_rep (needed for dh_ppc() and loo)
#' @param iter_warmup,iter_sampling  warmup / post-warmup draws PER CHAIN
#' @param adapt_delta,max_treedepth  NUTS settings
#' @param init NULL = cmdstanr default (uniform(-2, 2) on the unconstrained scale);
#'             a number such as 0.5 narrows that range
#' @param output_dir  folder for the CmdStan CSV files (default: a temporary folder).
#' @param iter,warmup,control  rstan-style arguments, accepted for old scripts and translated.
#' @param ...  passed to $sample(), e.g. refresh, show_messages, threads_per_chain
dh_fit <- function(dd, toy = NULL, ppc = TRUE, prior_only = FALSE,
                   stan_file = "dual_hurdle.stan", model = NULL,
                   chains = 4, parallel_chains = getOption("mc.cores", chains),
                   iter_warmup = 1000, iter_sampling = 1000,
                   adapt_delta = 0.8, max_treedepth = 10,
                   seed = 1, init = NULL, output_dir = NULL,
                   iter = NULL, warmup = NULL, control = NULL, ...) {
  if (!is.null(iter)) {                                  # rstan semantics: iter includes warmup
    iter_warmup <- warmup %||% floor(iter / 2); iter_sampling <- iter - iter_warmup
  } else if (!is.null(warmup)) iter_warmup <- warmup
  if (!is.null(control)) {
    adapt_delta <- control$adapt_delta %||% adapt_delta
    max_treedepth <- control$max_treedepth %||% max_treedepth
  }
  model <- model %||% dh_model(stan_file)
  sd_ <- dd$stan_data
  sd_$calc_ppc <- as.integer(ppc); sd_$prior_only <- as.integer(prior_only)
  if (!is.null(toy)) { .dh_check_toy(dd, toy); sd_$N_new <- nrow(toy$X_new); sd_$X_new <- toy$X_new }
  fit <- model$sample(data = sd_, chains = chains, parallel_chains = min(parallel_chains, chains),
                      iter_warmup = iter_warmup, iter_sampling = iter_sampling,
                      adapt_delta = adapt_delta, max_treedepth = max_treedepth,
                      seed = seed, init = init, output_dir = output_dir, ...)
  structure(list(fit = fit, dd = dd, toy = toy, model = model,
                 stan_file = normalizePath(model$stan_file(), mustWork = FALSE)),
            class = "dh_fit")
}

print.dh_fit <- function(x, ...) {
  print(x$dd)
  cat(sprintf("Fit: %d chains x %d post-warmup draws. Toy grid stored: %s\n",
              x$fit$num_chains(), x$fit$metadata()$iter_sampling,
              if (is.null(x$toy)) "no" else paste(nrow(x$toy$grid), "rows")))
  cat("Use dh_diagnose(), dh_coefs(), dh_predict().\n")
  invisible(x)
}

#' Save / load a fit. cmdstanr keeps draws in temporary CSV files that are read into R
#' lazily, so plain saveRDS() on a fresh fit can lose them. dh_save() reads everything
#' into memory first (same as cmdstanr's $save_object()).
dh_save <- function(res, file) {
  res$fit$draws()
  try(res$fit$sampler_diagnostics(), silent = TRUE)
  try(res$fit$init(), silent = TRUE)
  saveRDS(res, file)
  invisible(file)
}
dh_load <- function(file) readRDS(file)

# =============================================================================
# 4. Conditional predictions
# =============================================================================
# Population-level predictions for a design matrix, computed in R from the raw-scale
# coefficient draws beta_1 ... beta_4. Same formulas as the generated quantities block:
#   P = softmax(xb1, xb2, 0); mu = inv_logit(xb3); phi = exp(xb4); E[WOA] = P_adopt + mu * P_compr
# Returns a list of [draws x grid rows] matrices named like the Stan outputs.
.dh_predict_R <- function(res, X_new, seed = 1) {
  K <- as.integer(res$dd$stan_data$K)
  start <- c(0L, cumsum(K))[1:4]
  n <- nrow(X_new)
  xb <- lapply(1:4, function(s) {
    v <- paste0("beta_", s)
    B <- .dh_mat(res$fit$draws(variables = v), v, K[s] + 1)          # draws x (1 + K[s])
    Xs <- cbind(1, X_new[, start[s] + seq_len(K[s]), drop = FALSE])   # n x (1 + K[s])
    B %*% t(Xs)                                                       # draws x n
  })
  m <- pmax(xb[[1]], xb[[2]], 0)                                      # stable softmax
  e1 <- exp(xb[[1]] - m); e2 <- exp(xb[[2]] - m); e3 <- exp(-m)
  den <- e1 + e2 + e3
  Pd <- e1 / den; Pa <- e2 / den; Pc <- e3 / den
  mu <- stats::plogis(xb[[3]]); phi <- exp(xb[[4]])
  # one posterior predictive WOA per draw (shape parameters on the log scale, as in Stan)
  set.seed(seed)
  u <- stats::runif(length(Pd))
  cat_new <- ifelse(u < Pd, 1L, ifelse(u < Pd + Pa, 2L, 3L))
  clamp <- function(z) pmin(pmax(z, -40), 40)
  A <- exp(clamp(stats::plogis(xb[[3]], log.p = TRUE) + xb[[4]]))
  Bs <- exp(clamp(stats::plogis(xb[[3]], lower.tail = FALSE, log.p = TRUE) + xb[[4]]))
  woa <- ifelse(cat_new == 1L, 0, ifelse(cat_new == 2L, 1, stats::rbeta(length(A), A, Bs)))
  dims <- dim(Pd)
  list(P_decline_new = Pd, P_adopt_new = Pa, P_compr_new = Pc, mu_new = mu, phi_new = phi,
       ewoa_new = Pa + mu * Pc, woa_new = matrix(woa, dims[1], dims[2]),
       cat_new = matrix(cat_new, dims[1], dims[2]))
}

#' Long data frame: one row per posterior draw x toy-grid row.
#' Without `toy`, uses the predictions made during sampling for the grid given to dh_fit().
#' With `toy`, computes predictions for the new grid without refitting:
#'   method = "R"    (default) in R from the beta_1 ... beta_4 draws -- fast, and works on
#'                   reloaded fits without the compiled model;
#'   method = "stan" re-runs the Stan generated quantities block via $generate_quantities().
#' Both give the same population-level quantities (random effects = 0).
#' Columns: draw, .row, P_decline, P_adopt, P_compr, mu, phi, ewoa, woa, cat, + grid variables
dh_predict <- function(res, toy = NULL, ndraws = NULL, seed = 1, method = c("R", "stan")) {
  method <- match.arg(method)
  if (is.null(toy)) {
    toy <- res$toy %||% stop("No toy grid: pass `toy` or supply one to dh_fit().")
    message("Using the toy grid stored in this fit (varied: ", paste(toy$vary, collapse = ", "),
            "). To use a different grid, call dh_predict(res, new_toy) -- no refit needed.")
    draws <- res$fit$draws(variables = .gq_vars)
    ex <- lapply(stats::setNames(.gq_vars, .gq_vars), function(v) .dh_mat(draws, v, nrow(toy$grid)))
  } else if (method == "R") {
    .dh_check_toy(res$dd, toy)
    ex <- .dh_predict_R(res, toy$X_new, seed = seed)
  } else {
    .dh_check_toy(res$dd, toy)
    sd_ <- res$dd$stan_data
    sd_$calc_ppc <- 0L; sd_$N_new <- nrow(toy$X_new); sd_$X_new <- toy$X_new
    model <- res$model
    exe_ok <- tryCatch(!is.null(model) && file.exists(model$exe_file()), error = function(e) FALSE)
    if (!exe_ok) model <- dh_model(res$stan_file)
    csv_ok <- tryCatch(all(file.exists(res$fit$output_files())), error = function(e) FALSE)
    fp <- if (csv_ok) res$fit else res$fit$draws(format = "draws_array")
    gq <- tryCatch(
      model$generate_quantities(fitted_params = fp, data = sd_, seed = seed,
                                parallel_chains = min(getOption("mc.cores", 1), res$fit$num_chains())),
      error = function(e) stop("Stan's standalone generated quantities failed (", conditionMessage(e),
                               "). Use dh_predict(res, toy) with the default method = \"R\".", call. = FALSE))
    draws <- gq$draws(variables = .gq_vars)
    ex <- lapply(stats::setNames(.gq_vars, .gq_vars), function(v) .dh_mat(draws, v, nrow(toy$grid)))
  }
  n <- nrow(toy$grid)
  D <- nrow(ex$mu_new)
  sel <- if (is.null(ndraws) || ndraws >= D) seq_len(D) else { set.seed(seed); sort(sample.int(D, ndraws)) }
  flat <- function(m) as.vector(m[sel, , drop = FALSE])
  out <- data.frame(draw = rep(sel, times = n), .row = rep(seq_len(n), each = length(sel)),
                    P_decline = flat(ex$P_decline_new), P_adopt = flat(ex$P_adopt_new),
                    P_compr = flat(ex$P_compr_new), mu = flat(ex$mu_new), phi = flat(ex$phi_new),
                    ewoa = flat(ex$ewoa_new), woa = flat(ex$woa_new), cat = flat(ex$cat_new))
  out <- merge(out, toy$grid, by = ".row", sort = FALSE)
  attr(out, "vary") <- toy$vary
  out
}

# =============================================================================
# 5. Summaries, contrasts, plots
# =============================================================================
# average a quantity over every varied dimension not in `dims` (within draw)
.dh_collapse <- function(pred, what, dims) {
  dimsf <- ifelse(paste0(dims, ".f") %in% names(pred), paste0(dims, ".f"), dims)
  if (!length(dimsf)) dimsf <- NULL
  f <- stats::as.formula(paste0("`", what, "` ~ draw", paste0(" + `", dimsf, "`", collapse = "")))
  stats::aggregate(f, pred, mean)
}

#' Posterior mean / median / 95% CrI of `what`, by the varied variables in `by`
#' (default: all varied variables; others are averaged over within draw).
dh_summary <- function(pred, what = c("P_decline", "P_adopt", "P_compr", "mu", "ewoa"),
                       by = NULL, prob = 0.95) {
  by <- by %||% attr(pred, "vary")
  res <- lapply(what, function(w) {
    a <- .dh_collapse(pred, w, by); names(a)[names(a) == w] <- ".value"
    keys <- setdiff(names(a), c("draw", ".value"))
    g <- stats::aggregate(a$.value, a[keys], function(v)
      c(mean = mean(v), median = stats::median(v),
        lo = unname(stats::quantile(v, (1 - prob) / 2)), hi = unname(stats::quantile(v, 1 - (1 - prob) / 2))))
    g <- do.call(data.frame, g); names(g) <- sub("^x\\.", "", names(g))
    cbind(outcome = w, g)
  })
  do.call(rbind, res)
}

#' Posterior difference in `what` between two values of `var`, optionally within levels of `by`
#' (values may be factor levels, numeric values, or labels such as "+1 SD").
dh_contrast <- function(pred, var, from, to, what = "P_decline", by = NULL, prob = 0.95) {
  a <- .dh_collapse(pred, what, c(var, by)); names(a)[names(a) == what] <- ".value"
  vf <- if (paste0(var, ".f") %in% names(a)) paste0(var, ".f") else var
  match_val <- function(val) {
    if (as.character(val) %in% as.character(a[[vf]])) return(as.character(a[[vf]]) == as.character(val))
    hit <- vapply(as.character(a[[vf]]), function(l) any(grepl(as.character(val), l, fixed = TRUE)), logical(1))
    if (any(hit)) hit else stop("Value '", val, "' not found in ", var)
  }
  A <- a[match_val(from), ]; B <- a[match_val(to), ]
  keys <- c("draw", setdiff(names(a), c(vf, ".value", "draw")))
  m <- merge(A[, c(keys, ".value")], B[, c(keys, ".value")], by = keys, suffixes = c(".from", ".to"))
  m$diff <- m$.value.to - m$.value.from
  bykeys <- setdiff(keys, "draw")
  grp <- if (length(bykeys)) m[bykeys] else list(all = rep(1, nrow(m)))
  g <- stats::aggregate(m$diff, grp, function(v)
    c(median = stats::median(v), lo = unname(stats::quantile(v, (1 - prob) / 2)),
      hi = unname(stats::quantile(v, 1 - (1 - prob) / 2)), p_gt0 = mean(v > 0)))
  g <- do.call(data.frame, g); names(g) <- sub("^x\\.", "", names(g))
  cbind(outcome = what, contrast = paste(var, ":", to, "-", from), g)
}

.dh_palette <- c("skyblue", "firebrick1", "springgreen3", "orchid2", "gold", "grey")
.dh_ylab <- c(P_decline = "P(Decline)", P_adopt = "P(Adopt)", P_compr = "P(Compromise)",
              mu = expression(mu ~ "(mean WOA | compromise)"), phi = expression(phi), ewoa = "E[WOA]", woa = "WOA")

# legend guide with the title above the keys (ggplot2 >= 3.5 moved this to the theme)
.dh_new_gg <- function() utils::packageVersion("ggplot2") >= "3.5.0"
# title_pos = NULL uses the plot-wide setting (title above the keys); "left" puts it inline
.dh_guide <- function(nrow, order, title_pos = NULL) {
  if (.dh_new_gg()) {
    if (is.null(title_pos)) ggplot2::guide_legend(nrow = nrow, byrow = TRUE, order = order)
    else ggplot2::guide_legend(nrow = nrow, byrow = TRUE, order = order,
                               theme = ggplot2::theme(legend.title.position = title_pos))
  } else {
    ggplot2::guide_legend(nrow = nrow, byrow = TRUE, order = order, title.position = title_pos %||% "top")
  }
}
.dh_title_top <- function() {
  if (.dh_new_gg()) ggplot2::theme(legend.title.position = "top") else ggplot2::theme()
}

#' Violin plot of a conditional prediction.
#' @param what  "P_decline", "P_adopt", "P_compr", "mu", "phi", "ewoa", or "woa"
#'              ("woa" = full posterior predictive distribution of WOA)
#' @param x     varied variable on the x axis
#' @param fill  varied variable shown as dodged, colored violins (may equal `x`)
#' @param facet third (or more) varied variable(s) shown as separate wrapped panels,
#'              e.g. for a three-way interaction
#' @param facet_ncol  number of panel columns when `facet` is used
#' @param facet_cols,facet_rows  alternative to `facet`: a rows x columns grid of panels
#' @param means for what = "woa": which posterior predictive means to mark. "compromise"
#'              (circles; mean of draws with 0 < WOA < 1, as in the paper's Figs 4, 6, 8),
#'              "full" (triangles; mean of all draws incl. 0 and 1), or "both".
#' @param xlab,fill_lab,ylab  axis / legend titles
#' @param legend_size  legend text size relative to base_size (default 0.8)
#' @param legend_ncol  max legend keys per row before wrapping (default 3)
#' @param legend_position  "bottom" (default), "right", or "none"
#' Varied variables not mapped to any of these are averaged over (within draw); a message says which.
dh_plot <- function(pred, what = "P_decline", x, fill = NULL, facet = NULL, facet_ncol = NULL,
                    facet_cols = NULL, facet_rows = NULL, means = c("both", "compromise", "full"),
                    xlab = x, fill_lab = fill, ylab = NULL,
                    palette = .dh_palette, dodge = 0.9, base_size = 20, point_size = 2.5,
                    legend_size = 0.8, legend_ncol = 3, legend_position = "bottom") {
  means <- match.arg(means)
  panel <- c(facet, facet_cols, facet_rows)
  if (anyDuplicated(c(x, panel)) || any(fill %in% panel))
    stop("A variable is mapped more than once (only `fill` may repeat `x`).")
  if (length(facet) && length(c(facet_cols, facet_rows))) stop("Use either `facet` or `facet_cols`/`facet_rows`, not both.")
  dims <- unique(c(x, fill, panel))
  vary <- attr(pred, "vary")
  if (length(bad <- setdiff(dims, vary))) stop("Not varied in this prediction grid: ", paste(bad, collapse = ", "),
                                              ". Varied: ", paste(vary, collapse = ", "))
  if (length(avg <- setdiff(vary, dims))) message("Averaging over: ", paste(avg, collapse = ", "))
  lab <- function(v) if (paste0(v, ".f") %in% names(pred)) paste0(v, ".f") else v
  gx <- lab(x); gf <- if (is.null(fill)) NULL else lab(fill)
  keys <- paste0("`", vapply(dims, lab, ""), "`", collapse = " + ")

  if (what == "woa") {
    d <- pred; d$.value <- d$woa
    f <- stats::as.formula(paste("woa ~", keys))
    pc <- stats::aggregate(f, d[d$cat == 3, , drop = FALSE], mean); pc$.type <- "Compromise"
    pf <- stats::aggregate(f, d, mean); pf$.type <- "Full"
    pts <- switch(means, both = rbind(pc, pf), compromise = pc, full = pf)
    names(pts)[names(pts) == "woa"] <- ".value"
  } else {
    d <- .dh_collapse(pred, what, dims); d$.value <- d[[what]]
    pts <- stats::aggregate(stats::as.formula(paste(".value ~", keys)), d, mean)
  }

  base_aes <- if (is.null(gf)) ggplot2::aes(x = .data[[gx]], y = .data$.value) else
    ggplot2::aes(x = .data[[gx]], y = .data$.value, fill = .data[[gf]])
  pt_aes <- if (what == "woa") {
    if (is.null(gf)) ggplot2::aes(x = .data[[gx]], y = .data$.value, shape = .data$.type, group = 1) else
      ggplot2::aes(x = .data[[gx]], y = .data$.value, shape = .data$.type, group = .data[[gf]])
  } else {
    if (is.null(gf)) ggplot2::aes(x = .data[[gx]], y = .data$.value, group = 1) else
      ggplot2::aes(x = .data[[gx]], y = .data$.value, shape = .data[[gf]], group = .data[[gf]])
  }
  p <- ggplot2::ggplot(d, base_aes) +
    ggplot2::geom_violin(scale = "width", position = ggplot2::position_dodge(dodge), colour = "grey20") +
    ggplot2::geom_point(data = pts, mapping = pt_aes, inherit.aes = FALSE,
                        position = ggplot2::position_dodge(dodge), size = point_size) +
    ggplot2::coord_cartesian(ylim = if (what == "phi") NULL else c(0, 1)) +
    ggplot2::labs(x = xlab, y = ylab %||% .dh_ylab[[what]], fill = fill_lab,
                  shape = if (what == "woa") "Mean" else fill_lab) +
    ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(panel.grid = ggplot2::element_blank(), legend.position = legend_position,
                   legend.box = "vertical",                       # each legend on its own line
                   legend.box.just = "left",                      # ...and left-aligned with each other
                   legend.text = ggplot2::element_text(size = ggplot2::rel(legend_size)),
                   legend.title = ggplot2::element_text(size = ggplot2::rel(legend_size + 0.05)),
                   legend.spacing.y = ggplot2::unit(0.2, "lines"),
                   legend.margin = ggplot2::margin(2, 2, 2, 2))
  if (what != "phi") p <- p + ggplot2::geom_hline(yintercept = 0.5, linetype = 3)
  if (what == "woa") p <- p + ggplot2::scale_shape_manual(values = c(Compromise = 16, Full = 17))
  # legends: title above the keys, at most legend_ncol keys per row
  n_fill <- if (is.null(gf)) 0L else length(unique(d[[gf]]))
  g_fill <- .dh_guide(nrow = max(1L, ceiling(n_fill / legend_ncol)), order = 1)
  g_mean <- .dh_guide(nrow = 1, order = 2, title_pos = "left")   # short: "Mean  * Compromise  ^ Full"
  p <- p + if (what == "woa") ggplot2::guides(fill = g_fill, shape = g_mean) else
    ggplot2::guides(fill = g_fill, shape = g_fill)          # identical guides -> one merged legend
  p <- p + .dh_title_top()
  if (!is.null(gf)) p <- p + ggplot2::scale_fill_manual(values = rep_len(palette, length(unique(d[[gf]]))))
  strip_lab <- function(df) { names(df) <- sub("\\.f$", "", names(df)); ggplot2::label_both(df) }
  q <- function(v) if (length(v)) paste0("`", vapply(v, lab, ""), "`", collapse = " + ") else "."
  if (length(facet)) {
    p <- p + ggplot2::facet_wrap(stats::as.formula(paste("~", q(facet))), ncol = facet_ncol, labeller = strip_lab)
  } else if (length(c(facet_cols, facet_rows))) {
    p <- p + ggplot2::facet_grid(stats::as.formula(paste(q(facet_rows), "~", q(facet_cols))), labeller = strip_lab)
  }
  p
}

#' The three stage-1 panels plus the WOA panel, as a named list of ggplots
dh_plot_all <- function(pred, ...) {
  list(decline = dh_plot(pred, "P_decline", ...), adopt = dh_plot(pred, "P_adopt", ...),
       compromise = dh_plot(pred, "P_compr", ...), woa = dh_plot(pred, "woa", ...))
}

# ---- coefficients, person-level tendencies, posterior predictive check --------
#' Posterior summary of coefficients on the RAW predictor scale (logit for decline / adopt / mu,
#' log for phi), with Rhat and bulk / tail ESS. Compare with the paper's beta_1 ... beta_4.
dh_coefs <- function(res, probs = c(0.025, 0.5, 0.975)) {
  out <- lapply(seq_along(.submodels), function(s) {
    sm <- res$fit$summary(variables = paste0("beta_", s), "mean", "sd",
                          ~ posterior::quantile2(.x, probs = probs),
                          "rhat", "ess_bulk", "ess_tail")
    data.frame(submodel = .submodels[s], term = res$dd$coef_names[[s]],
               as.data.frame(sm)[, -1, drop = FALSE], row.names = NULL, check.names = FALSE)
  })
  do.call(rbind, out)
}

#' Participant-level decline / adopt / compromise probabilities at average predictor values
#' (posterior means of the group-level intercepts, as in the paper's Fig. 15)
dh_person_probs <- function(res) {
  if (res$dd$stan_data$M_1 == 0) stop("Model has no group-level effects.")
  N1 <- res$dd$stan_data$N_1
  a <- colMeans(.dh_mat(res$fit$draws(variables = "a_std"), "a_std", 4))
  r <- res$fit$draws(variables = "r_1")
  m <- unclass(posterior::as_draws_matrix(r))
  r_dec <- colMeans(m[, sprintf("r_1[1,%d,1]", seq_len(N1)), drop = FALSE])
  r_adp <- colMeans(m[, sprintf("r_1[2,%d,1]", seq_len(N1)), drop = FALSE])
  e1 <- a[1] + r_dec; e2 <- a[2] + r_adp; den <- 1 + exp(e1) + exp(e2)
  data.frame(id = res$dd$id_levels, Decline = exp(e1) / den, Adopt = exp(e2) / den,
             Compromise = 1 / den, row.names = NULL)
}

#' Violins + jittered points of the participant-level probabilities (Fig. 6 of the write-up)
dh_plot_persons <- function(res, colours = c("skyblue", "firebrick1", "violet"), base_size = 20) {
  pp <- dh_person_probs(res)
  long <- data.frame(Parameter = factor(rep(c("Decline", "Adopt", "Compromise"), each = nrow(pp)),
                                        levels = c("Decline", "Adopt", "Compromise")),
                     P = c(pp$Decline, pp$Adopt, pp$Compromise))
  ggplot2::ggplot(long, ggplot2::aes(.data$Parameter, .data$P, fill = .data$Parameter, colour = .data$Parameter)) +
    ggplot2::geom_violin(alpha = 0.4) +
    ggplot2::geom_point(position = ggplot2::position_jitter(width = 0.35, height = 0, seed = 1), size = 2) +
    ggplot2::scale_fill_manual(values = colours) + ggplot2::scale_colour_manual(values = colours) +
    ggplot2::labs(x = "Intercept", y = "Probability") + ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(panel.grid = ggplot2::element_blank(), legend.position = "none")
}

#' Posterior predictive density overlay (needs dh_fit(ppc = TRUE))
dh_ppc <- function(res, n = 50, seed = 1) {
  if (!requireNamespace("bayesplot", quietly = TRUE)) stop("Install bayesplot.")
  N <- res$dd$stan_data$N
  yrep <- .dh_mat(res$fit$draws(variables = "y_rep"), "y_rep", N)
  set.seed(seed)
  bayesplot::ppc_dens_overlay(as.vector(res$dd$stan_data$y), yrep[sample.int(nrow(yrep), n), , drop = FALSE]) +
    ggplot2::theme(legend.position = "bottom")
}

#' Pointwise log-likelihood matrix for loo::loo() (needs dh_fit(ppc = TRUE)), e.g.
#' loo::loo(dh_log_lik(res), r_eff = loo::relative_eff(exp(dh_log_lik(res, array = TRUE))))
dh_log_lik <- function(res, array = FALSE) {
  ll <- res$fit$draws(variables = "log_lik")
  if (array) unclass(ll) else .dh_mat(ll, "log_lik", res$dd$stan_data$N)
}

# =============================================================================
# 6. Sampler diagnostics
# =============================================================================
# names of the standardized coefficients b_std[k], in Stan order (decline | adopt | mu | phi)
.dh_bstd_names <- function(res) {
  nm <- unlist(lapply(.submodels, function(s) paste0(s, ": ", res$dd$coef_names[[s]][-1])))
  stats::setNames(paste0("b_std[", seq_along(nm), "]"), nm)
}

# sampler diagnostics as a plain [iteration x chain x variable] array
.dh_sdiag <- function(res) unclass(res$fit$sampler_diagnostics(format = "draws_array"))

# nuts_params-style data frame for bayesplot (Chain, Iteration, Parameter, Value)
.dh_np <- function(res) {
  s <- .dh_sdiag(res); d <- dim(s)
  data.frame(Chain = rep(rep(seq_len(d[2]), each = d[1]), times = d[3]),
             Iteration = rep(seq_len(d[1]), times = d[2] * d[3]),
             Parameter = factor(rep(dimnames(s)[[3]], each = d[1] * d[2])),
             Value = as.vector(s))
}

#' One-stop sampler diagnostic: per-chain divergences, treedepth hits, step size, E-BFMI,
#' mean lp__, plus worst Rhat / ESS parameters. Look for ONE OR TWO chains that differ.
dh_diagnose <- function(res, n_worst = 8) {
  s <- .dh_sdiag(res)
  md <- res$fit$metadata()$max_treedepth %||% res$fit$metadata()$max_depth %||% 10
  lp <- unclass(res$fit$draws(variables = "lp__", format = "draws_array"))[, , 1, drop = FALSE]
  per_chain <- function(v, f) apply(s[, , v, drop = FALSE], 2, f)
  chain_tab <- data.frame(
    chain = seq_len(dim(s)[2]),
    divergent = per_chain("divergent__", sum),
    hit_max_treedepth = per_chain("treedepth__", function(t) sum(t >= md)),
    stepsize = per_chain("stepsize__", function(t) t[1]),
    mean_leapfrog = per_chain("n_leapfrog__", mean),
    ebfmi = per_chain("energy__", function(e) { e <- as.vector(e); sum(diff(e)^2) / (length(e) - 1) / stats::var(e) }),
    mean_lp = apply(lp, 2, mean), iter = dim(s)[1], row.names = NULL)
  cat("Per-chain sampler diagnostics (post-warmup)\n"); print(chain_tab, row.names = FALSE)
  sm <- as.data.frame(res$fit$summary(variables = .dh_vars(res, c("a_std", "b_std", "sd_1", "sd_x")),
                                      "rhat", "ess_bulk", "ess_tail"))
  sm <- sm[!is.na(sm$rhat), , drop = FALSE]
  nm <- .dh_bstd_names(res)
  lab <- sm$variable; hit <- match(lab, nm); lab[!is.na(hit)] <- names(nm)[hit[!is.na(hit)]]
  w <- data.frame(parameter = lab, Rhat = sm$rhat, ess_bulk = sm$ess_bulk, ess_tail = sm$ess_tail)
  cat("\nHighest Rhat:\n"); print(utils::head(w[order(-w$Rhat), ], n_worst), row.names = FALSE)
  cat("\nLowest bulk ESS:\n"); print(utils::head(w[order(w$ess_bulk), ], n_worst), row.names = FALSE)
  if (nrow(chain_tab) > 1 && sum(chain_tab$divergent) > 0 &&
      any(chain_tab$divergent > 0.5 * sum(chain_tab$divergent)))
    cat("\n>> Divergences are concentrated in specific chain(s): suspect a stuck chain.\n")
  invisible(list(chains = chain_tab, worst = w))
}

#' Where do the divergences live? For each parameter: mean in divergent minus non-divergent
#' draws, in posterior SDs. Large |z| marks the parameters whose region causes trouble.
dh_div_params <- function(res, top = 15, pars = c("a_std", "b_std", "sd_1", "sd_x")) {
  arr <- unclass(res$fit$draws(variables = .dh_vars(res, pars), format = "draws_array"))
  div <- as.vector(.dh_sdiag(res)[, , "divergent__"]) == 1
  if (sum(div) == 0) { message("No divergent transitions."); return(invisible(NULL)) }
  X <- matrix(arr, nrow = dim(arr)[1] * dim(arr)[2], dimnames = list(NULL, dimnames(arr)[[3]]))
  z <- apply(X, 2, function(v) (mean(v[div]) - mean(v[!div])) / stats::sd(v))
  nm <- .dh_bstd_names(res); lab <- names(z); hit <- match(lab, nm); lab[!is.na(hit)] <- names(nm)[hit[!is.na(hit)]]
  out <- data.frame(parameter = lab, z_div_minus_nondiv = z, row.names = NULL)
  utils::head(out[order(-abs(out$z_div_minus_nondiv)), ], top)
}

#' Pairs plot with divergent transitions in red (needs bayesplot).
#' @param pars  parameter names as Stan knows them, e.g. c("a_std[1]", "sd_1[1,1]", "b_std[3]"),
#'              OR one of the shortcuts "intercepts", "sd_decline", "sd_adopt", "sd_mu", "sd_phi"
#'              (group-level SDs), OR term names from dh_coefs() such as
#'              "decline: Information_condition" (standardized coefficients).
#'              Keep it to ~6 parameters; more is unreadable.
dh_pairs <- function(res, pars = "intercepts", log_sd = TRUE, ...) {
  if (!requireNamespace("bayesplot", quietly = TRUE)) stop("Install bayesplot.")
  M <- res$dd$stan_data$M_1
  short <- list(intercepts = paste0("a_std[", 1:4, "]"),
                sd_decline = paste0("sd_1[1,", seq_len(M), "]"), sd_adopt = paste0("sd_1[2,", seq_len(M), "]"),
                sd_mu = paste0("sd_1[3,", seq_len(M), "]"), sd_phi = paste0("sd_1[4,", seq_len(M), "]"))
  nm <- .dh_bstd_names(res)
  pars <- unlist(lapply(pars, function(p) if (p %in% names(short)) short[[p]] else if (p %in% names(nm)) nm[[p]] else p))
  x <- unclass(res$fit$draws(variables = pars, format = "draws_array"))
  tf <- if (log_sd) stats::setNames(rep(list("log"), sum(grepl("^sd_", pars))), pars[grepl("^sd_", pars)]) else list()
  bayesplot::mcmc_pairs(x, np = .dh_np(res), transformations = tf,
                        np_style = bayesplot::pairs_style_np(div_color = "red", div_size = 2, div_alpha = 0.9),
                        off_diag_args = list(size = 0.7, alpha = 0.3), ...)
}

#' Funnel check: log group-level SD against one standardized group effect z, divergences in red.
#' term = which group-level term (1 = intercept, 2 = first slope, ...), level = which participant.
dh_funnel <- function(res, submodel = "decline", term = 1, level = 1) {
  if (!requireNamespace("bayesplot", quietly = TRUE)) stop("Install bayesplot.")
  s <- match(submodel, .submodels)
  p <- c(sprintf("sd_1[%d,%d]", s, term), sprintf("z_1[%d,%d,%d]", s, term, level))
  x <- unclass(res$fit$draws(variables = p, format = "draws_array"))
  bayesplot::mcmc_scatter(x, pars = p, np = .dh_np(res), transformations = stats::setNames(list("log"), p[1]),
                          np_style = bayesplot::scatter_style_np(div_color = "red", div_size = 2, div_alpha = 0.9))
}

# =============================================================================
# 7. Simulated data (for trying the code without real data)
# =============================================================================
#' Simulate a Study-1-like data set: person-level 0/1 condition, trial-level distance,
#' decline most likely at small distances, rare adoption, random intercepts.
dh_simulate <- function(n_id = 60, n_trials = 20, seed = 1) {
  set.seed(seed)
  n <- n_id * n_trials
  id <- rep(seq_len(n_id), each = n_trials)
  cond <- rep(stats::rbinom(n_id, 1, 0.5), each = n_trials)
  dist <- stats::runif(n, 2, 60)
  dc <- (dist - 30) / 15
  u <- matrix(stats::rnorm(n_id * 3, 0, c(1.5, 1, 0.5)), n_id, 3, byrow = TRUE)
  e1 <- -1.5 - 1.5 * dc + 0.8 * dc^2 + u[id, 1]               # decline vs compromise
  e2 <- -2.5 - 0.3 * dc + u[id, 2]                            # adopt vs compromise
  m <- 0.6 + 0.2 * cond + 0.2 * dc * cond - 0.3 * dc^2 + u[id, 3]
  phi <- exp(1.5)
  P <- cbind(exp(e1), exp(e2), 1); P <- P / rowSums(P)
  cat <- vapply(seq_len(n), function(i) sample.int(3, 1, prob = P[i, ]), 1L)
  w <- stats::rbeta(n, stats::plogis(m) * phi, (1 - stats::plogis(m)) * phi)
  w <- pmin(pmax(w, 1e-6), 1 - 1e-6)
  data.frame(id = factor(id), Information_condition = cond, Distance = dist,
             WOA = ifelse(cat == 1, 0, ifelse(cat == 2, 1, w)))
}
