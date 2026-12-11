// =============================================================================
// Dual hurdle beta model for advice utilization
// Himmelstein (2022), Journal of Mathematical Psychology, 110, 102695
//
// NOTATION (paper -> this file)
//   Stage 1: three-category multinomial logit, reference category = compromise
//     category 1 = decline    (WOA == 0)   linear predictor  xb[1] = beta_1 X   (paper Eq. 4, eta_1)
//     category 2 = adopt      (WOA == 1)   linear predictor  xb[2] = beta_2 X   (paper Eq. 4, eta_2)
//     category 3 = compromise (0 < WOA < 1)    fixed at 0 (reference)
//   Stage 2: Beta(phi * mu, phi * (1 - mu)) for compromise cases only
//     mu  = inv_logit(xb[3]),  xb[3] = beta_3 X     (paper Eq. 4, mu)
//     phi = exp(xb[4]),        xb[4] = beta_4 X     (paper Eq. 4, phi)
//   Probabilities (paper Eq. 2):
//     P_decline = eta_1, P_adopt = eta_2, P_compr = 1 - eta_1 - eta_2
//   Expected WOA (paper Eq. 6):  E[WOA] = P_adopt + mu * P_compr
//
// USE
//   Run from R with cmdstanr through dual_hurdle_helpers.R (dh_data -> dh_toy ->
//   dh_fit -> dh_predict). The helpers build every data element below; you
//   should not need to write the data list by hand. Needs CmdStan >= 2.26.
//
// DESIGN
//   * One file for any number of predictors, any number of random-effect terms,
//     and optional extra random-intercept grouping factors (e.g., items).
//     Each submodel (decline, adopt, mu, phi) can have its own predictors.
//   * Predictors are centered and (if continuous) scaled INSIDE Stan, so the
//     sampler works on a well-conditioned scale. Priors on b_std are therefore
//     "per SD" for continuous predictors and "per unit" for 0/1 dummies.
//     Coefficients are back-transformed to the raw scale in generated
//     quantities (beta_1 ... beta_4). This, together with the log-scale beta
//     construction below, removes the need for restricted inits (init_r = .2).
//   * The beta shape parameters are built on the log scale
//       log A = log_inv_logit(xb_mu) + xb_phi,  log B = log1m_inv_logit(xb_mu) + xb_phi
//     so that A or B can never round to exactly 0 (or Inf) when inv_logit()
//     saturates. A final clamp (+/- 40 on the log scale) is a safety net only.
//   * The likelihood is vectorized (no per-observation loop over the beta part).
//   * Conditional predictions for a "toy" grid (X_new) are produced in
//     generated quantities. They can be re-run for a different grid without
//     re-fitting via cmdstanr's $generate_quantities() (dh_predict(res, toy)).
// =============================================================================

functions {
  // correlated, scaled group-level effects (non-centered parameterization)
  matrix scale_r_cor(matrix z, vector sd, matrix L) {
    return transpose(diag_pre_multiply(sd, L) * z);
  }

  // v[start:(start + len - 1)], returning an empty vector when len == 0
  vector seg(vector v, int start, int len) {
    if (len == 0) return rep_vector(0, 0);
    return v[start:(start + len - 1)];
  }

  // Beta(mu, phi) log density with logit(mu) = xb_mu and log(phi) = xb_phi,
  // computed on the log scale to avoid shape parameters of exactly 0 / Inf.
  real beta_mu_phi_lpdf(vector y, vector xb_mu, vector xb_phi) {
    int n = num_elements(y);
    real lim = 40;
    vector[n] log_A = log_inv_logit(xb_mu) + xb_phi;
    vector[n] log_B = log1m_inv_logit(xb_mu) + xb_phi;
    for (i in 1:n) {
      log_A[i] = fmin(fmax(log_A[i], -lim), lim);
      log_B[i] = fmin(fmax(log_B[i], -lim), lim);
    }
    return beta_lpdf(y | exp(log_A), exp(log_B));
  }

  real beta_mu_phi_rng(real xb_mu, real xb_phi) {
    real lim = 40;
    real A = exp(fmin(fmax(log_inv_logit(xb_mu) + xb_phi, -lim), lim));
    real B = exp(fmin(fmax(log1m_inv_logit(xb_mu) + xb_phi, -lim), lim));
    return beta_rng(A, B);
  }

  // Linear predictors of the four submodels for the observed data:
  //   intercept + fixed effects + group-level effects
  array[] vector linear_predictors(vector a, vector b, matrix Xs,
                                   array[] int K_start, array[] int K,
                                   array[] matrix r_1, array[] int J_1, matrix Z_1,
                                   matrix r_x, array[,] int J_x) {
    int N = rows(Xs);
    int M_1 = cols(Z_1);
    int G_x = dims(J_x)[2];
    array[4] vector[N] xb;
    for (s in 1:4) {
      xb[s] = rep_vector(a[s], N);
      if (K[s] > 0) {
        xb[s] += Xs[:, K_start[s]:(K_start[s] + K[s] - 1)]
                 * b[K_start[s]:(K_start[s] + K[s] - 1)];
      }
      if (M_1 > 0) {
        xb[s] += rows_dot_product(r_1[s][J_1], Z_1);
      }
      for (g in 1:G_x) {
        xb[s] += r_x[J_x[:, g], s];
      }
    }
    return xb;
  }
}

data {
  int<lower=1> N;                          // number of observations
  array[N] int<lower=1, upper=3> cat;      // 1 = decline, 2 = adopt, 3 = compromise
  vector<lower=0, upper=1>[N] y;           // WOA (only used when cat == 3)

  // ---- population-level (fixed) effects -----------------------------------
  // X holds the design matrices of the four submodels side by side
  // (decline | adopt | mu | phi), without intercept columns.
  array[4] int<lower=0> K;                 // # predictors in each submodel
  matrix[N, sum(K)] X;
  vector[sum(K)] x_center;                 // centering constant per column
  vector<lower=0>[sum(K)] x_scale;         // scaling constant per column (1 = unscaled)

  // ---- group-level effects, main grouping factor (e.g., participant) -----
  int<lower=1> N_1;                        // number of levels
  int<lower=0> M_1;                        // number of group-level terms (intercept + slopes)
  array[N] int<lower=1, upper=N_1> J_1;    // level of each observation
  matrix[N, M_1] Z_1;                      // group-level predictors (column 1 = intercept)
  // re_mask[s, m] = 1 if group-level term m is used in submodel s (decline, adopt, mu, phi), else 0.
  // Switching off terms the data cannot identify (e.g., random slopes for a rare 'adopt') removes
  // them from the likelihood; their parameters then just follow the prior.
  matrix<lower=0, upper=1>[4, M_1] re_mask;

  // ---- additional grouping factors with random intercepts only (e.g., item)
  int<lower=0> G_x;
  array[G_x] int<lower=1> N_x;             // # levels of each extra factor
  array[N, G_x] int<lower=1> J_x;          // level (within factor) of each observation

  // ---- priors --------------------------------------------------------------
  vector<lower=0>[4] prior_sd_intercept;   // N(0, sd) on the centered intercepts
  vector<lower=0>[4] prior_sd_b;           // N(0, sd) on standardized coefficients
  real<lower=0> prior_scale_sd;            // half-Student-t(3, 0, scale) on group-level SDs
  real<lower=0> prior_lkj;                 // LKJ(eta) on group-level correlations

  // ---- options ------------------------------------------------------------
  int<lower=0, upper=1> prior_only;        // 1 = ignore the likelihood
  int<lower=0, upper=1> calc_ppc;          // 1 = compute log_lik and y_rep

  // ---- "toy" data for conditional predictions -----------------------------
  int<lower=0> N_new;
  matrix[N_new, sum(K)] X_new;             // raw (unscaled) design matrix, same columns as X
}

transformed data {
  int K_tot = sum(K);
  array[4] int K_start;
  matrix[N, K_tot] Xs;                     // centered and scaled predictors
  vector[N] is_decline;
  vector[N] is_adopt;
  int N_c = 0;                             // number of compromise observations
  int N_x_tot = sum(N_x);
  array[G_x] int x_start;
  array[G_x] int x_end;
  array[N, G_x] int J_x_all;               // J_x offset into the stacked extra-factor levels

  K_start[1] = 1;
  for (s in 2:4) K_start[s] = K_start[s - 1] + K[s - 1];

  if (K_tot > 0) {
    Xs = (X - rep_matrix(x_center', N)) ./ rep_matrix(x_scale', N);
  }

  for (n in 1:N) {
    is_decline[n] = cat[n] == 1;
    is_adopt[n] = cat[n] == 2;
    if (cat[n] == 3) {
      N_c += 1;
      if (y[n] <= 0 || y[n] >= 1) {
        reject("Compromise observation ", n, " has WOA = ", y[n], "; must be strictly in (0, 1)");
      }
    }
  }
  array[N_c] int idx_c;                    // rows that are compromise cases
  {
    int pos = 0;
    for (n in 1:N) {
      if (cat[n] == 3) {
        pos += 1;
        idx_c[pos] = n;
      }
    }
  }
  vector[N_c] y_c = y[idx_c];

  for (g in 1:G_x) {
    x_start[g] = (g == 1) ? 1 : x_end[g - 1] + 1;
    x_end[g] = x_start[g] + N_x[g] - 1;
    for (n in 1:N) {
      if (J_x[n, g] > N_x[g]) reject("J_x[", n, ",", g, "] exceeds N_x[", g, "]");
      J_x_all[n, g] = J_x[n, g] + x_start[g] - 1;
    }
  }
}

parameters {
  vector[4] a_std;                         // intercepts at the centered predictors
  vector[K_tot] b_std;                     // standardized coefficients (4 submodels stacked)

  // group-level effects: independent across submodels, correlated across terms
  array[4] vector<lower=0>[M_1] sd_1;
  array[4] matrix[M_1, N_1] z_1;
  array[4] cholesky_factor_corr[M_1] L_1;

  // extra random-intercept factors
  matrix<lower=0>[4, G_x] sd_x;
  matrix[N_x_tot, 4] z_x;
}

transformed parameters {
  array[4] matrix[N_1, M_1] r_1;           // group-level effects, main factor
  matrix[N_x_tot, 4] r_x;                  // group-level intercepts, extra factors
  for (s in 1:4) {
    r_1[s] = scale_r_cor(z_1[s], sd_1[s], L_1[s]) .* rep_matrix(re_mask[s], N_1);
  }
  for (g in 1:G_x) {
    for (s in 1:4) {
      r_x[x_start[g]:x_end[g], s] = sd_x[s, g] * z_x[x_start[g]:x_end[g], s];
    }
  }
}

model {
  // ---- priors --------------------------------------------------------------
  a_std ~ normal(0, prior_sd_intercept);
  for (s in 1:4) {
    if (K[s] > 0) {
      b_std[K_start[s]:(K_start[s] + K[s] - 1)] ~ normal(0, prior_sd_b[s]);
    }
    if (M_1 > 0) {
      sd_1[s] ~ student_t(3, 0, prior_scale_sd);
      to_vector(z_1[s]) ~ std_normal();
      L_1[s] ~ lkj_corr_cholesky(prior_lkj);
    }
  }
  if (G_x > 0) {
    to_vector(sd_x) ~ student_t(3, 0, prior_scale_sd);
    to_vector(z_x) ~ std_normal();
  }

  // ---- likelihood ----------------------------------------------------------
  if (!prior_only) {
    array[4] vector[N] xb = linear_predictors(a_std, b_std, Xs, K_start, K,
                                              r_1, J_1, Z_1, r_x, J_x_all);
    // Stage 1: multinomial logit, log(1 + exp(xb1) + exp(xb2)) normalizer
    vector[N] log_norm;
    for (n in 1:N) {
      log_norm[n] = log1p_exp(log_sum_exp(xb[1][n], xb[2][n]));
    }
    target += dot_product(is_decline, xb[1]) + dot_product(is_adopt, xb[2])
              - sum(log_norm);
    // Stage 2: beta likelihood, compromise cases only
    if (N_c > 0) {
      y_c ~ beta_mu_phi(xb[3][idx_c], xb[4][idx_c]);
    }
  }
}

generated quantities {
  // coefficients on the RAW predictor scale; element 1 is the intercept at X = 0
  vector[K[1] + 1] beta_1;                 // decline (logit, vs. compromise)
  vector[K[2] + 1] beta_2;                 // adopt   (logit, vs. compromise)
  vector[K[3] + 1] beta_3;                 // mu      (logit)
  vector[K[4] + 1] beta_4;                 // phi     (log)

  // posterior predictive checks / pointwise log-likelihood (optional)
  vector[calc_ppc ? N : 0] log_lik;
  vector[calc_ppc ? N : 0] y_rep;

  // conditional predictions for the toy grid (population level, group effects = 0)
  vector[N_new] P_decline_new;             // eta_1 in the paper
  vector[N_new] P_adopt_new;               // eta_2 in the paper
  vector[N_new] P_compr_new;               // 1 - eta_1 - eta_2
  vector[N_new] mu_new;                    // mean of the beta, given compromise
  vector[N_new] phi_new;                   // precision of the beta, given compromise
  vector[N_new] ewoa_new;                  // E[WOA] = P_adopt + mu * P_compr
  vector[N_new] woa_new;                   // one posterior predictive draw of WOA
  array[N_new] int cat_new;                // its category (1 decline, 2 adopt, 3 compromise)

  {
    vector[K_tot] b_raw = b_std ./ x_scale;
    vector[4] a_raw;
    for (s in 1:4) {
      if (K[s] > 0) {
        a_raw[s] = a_std[s] - dot_product(x_center[K_start[s]:(K_start[s] + K[s] - 1)],
                                          b_raw[K_start[s]:(K_start[s] + K[s] - 1)]);
      } else {
        a_raw[s] = a_std[s];
      }
    }
    beta_1 = append_row(a_raw[1], seg(b_raw, K_start[1], K[1]));
    beta_2 = append_row(a_raw[2], seg(b_raw, K_start[2], K[2]));
    beta_3 = append_row(a_raw[3], seg(b_raw, K_start[3], K[3]));
    beta_4 = append_row(a_raw[4], seg(b_raw, K_start[4], K[4]));

    if (calc_ppc) {
      array[4] vector[N] xb = linear_predictors(a_std, b_std, Xs, K_start, K,
                                                r_1, J_1, Z_1, r_x, J_x_all);
      for (n in 1:N) {
        vector[3] p = softmax([xb[1][n], xb[2][n], 0]');
        int c = categorical_rng(p);
        y_rep[n] = (c == 1) ? 0 : ((c == 2) ? 1 : beta_mu_phi_rng(xb[3][n], xb[4][n]));
        log_lik[n] = log(p[cat[n]]);
        if (cat[n] == 3) {
          log_lik[n] += beta_mu_phi_lpdf(rep_vector(y[n], 1) | rep_vector(xb[3][n], 1),
                                         rep_vector(xb[4][n], 1));
        }
      }
    }

    for (i in 1:N_new) {
      array[4] real xbn;
      for (s in 1:4) {
        xbn[s] = a_raw[s];
        if (K[s] > 0) {
          xbn[s] += dot_product(X_new[i, K_start[s]:(K_start[s] + K[s] - 1)],
                                b_raw[K_start[s]:(K_start[s] + K[s] - 1)]');
        }
      }
      vector[3] p = softmax([xbn[1], xbn[2], 0]');
      P_decline_new[i] = p[1];
      P_adopt_new[i] = p[2];
      P_compr_new[i] = p[3];
      mu_new[i] = inv_logit(xbn[3]);
      phi_new[i] = exp(xbn[4]);
      ewoa_new[i] = p[2] + mu_new[i] * p[3];
      cat_new[i] = categorical_rng(p);
      woa_new[i] = (cat_new[i] == 1) ? 0 : ((cat_new[i] == 2) ? 1
                   : beta_mu_phi_rng(xbn[3], xbn[4]));
    }
  }
}
