/*
 * Exact statistical estimators and O(B) confidence intervals in C11.
 *
 * Implements correlation from 5 sufficient sums, centered O(n) leave-one-out
 * jackknife, Hyndman-Fan type 7 linear quantiles (matching SciPy 1.18) via O(B)
 * Floyd-Rivest selection (zero full O(B log B) sort), and standard, percentile,
 * and BCa confidence intervals (Efron & Tibshirani 1993).
 */

#include "gpu_bootstrap.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double INV_SQRT2 = 0.70710678118654752440;
static const double INV_SQRT2PI = 0.39894228040143267794;

/* Standard normal CDF Phi(x) via IEEE-754 erfc. */
static double normal_cdf(double x) {
  return 0.5 * erfc(-x * INV_SQRT2);
}

/*
 * Standard normal inverse CDF Phi^-1(p) via Acklam's rational approximation
 * followed by one Halley refinement step to full IEEE-754 double precision.
 */
static double normal_ppf(double p) {
  if (isnan(p)) return NAN;
  if (p <= 0.0) return -INFINITY;
  if (p >= 1.0) return INFINITY;

  static const double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
  };
  static const double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01,
  };
  static const double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
  };
  static const double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00,
  };

  const double p_low = 0.02425;
  const double p_high = 1.0 - p_low;
  double x;

  if (p < p_low) {
    double q = sqrt(-2.0 * log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (p <= p_high) {
    double q = p - 0.5;
    double r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    double q = sqrt(-2.0 * log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }

  /* One Halley refinement step brings error below 1e-15 across (0, 1). */
  double err = normal_cdf(x) - p;
  double pdf = INV_SQRT2PI * exp(-0.5 * x * x);
  if (pdf > 0.0) {
    double u = err / pdf;
    x -= u / (1.0 + 0.5 * x * u);
  }
  return x;
}

static inline void swap_double(double* x, double* y) {
  double t = *x;
  *x = *y;
  *y = t;
}

/*
 * Exact O(B) Floyd-Rivest selection (Algorithm 489, CACM 1975) on finite doubles.
 * Rearranges a[left..right] so that a[k] holds the exact k-th order statistic,
 * with a[left..k-1] <= a[k] <= a[k+1..right].
 */
static void select_kth(double* a, int64_t left, int64_t right, int64_t k) {
  while (right > left) {
    if (right - left > 600) {
      double n = (double)(right - left + 1);
      double i = (double)(k - left + 1);
      double z = log(n);
      double s = 0.5 * exp(2.0 * z / 3.0);
      double sd = 0.5 * sqrt(z * s * (n - s) / n) * ((i - n * 0.5 < 0.0) ? -1.0 : 1.0);
      int64_t new_left = (int64_t)floor((double)k - i * s / n + sd);
      int64_t new_right = (int64_t)floor((double)k + (n - i) * s / n + sd);
      if (new_left < left) new_left = left;
      if (new_right > right) new_right = right;
      if (new_left > k) new_left = k;
      if (new_right < k) new_right = k;
      if (new_left > left || new_right < right) {
        select_kth(a, new_left, new_right, k);
      }
    }
    double t = a[k];
    int64_t i = left;
    int64_t j = right;
    swap_double(&a[left], &a[k]);
    if (a[right] > t) swap_double(&a[right], &a[left]);
    while (i < j) {
      swap_double(&a[i], &a[j]);
      ++i;
      --j;
      while (a[i] < t) ++i;
      while (a[j] > t) --j;
    }
    if (a[left] == t) {
      swap_double(&a[left], &a[j]);
    } else {
      ++j;
      swap_double(&a[j], &a[right]);
    }
    if (j <= k) left = j + 1;
    if (k <= j) right = j - 1;
  }
}

typedef struct {
  int64_t lo;
  int64_t hi;
  double g;
  double* dst;
} quantile_req_t;

static void init_quantile_req(quantile_req_t* req, int64_t B, double p, double* dst) {
  req->dst = dst;
  if (isnan(p)) {
    req->lo = -1;
    req->hi = -1;
    req->g = NAN;
    return;
  }
  if (p <= 0.0) {
    req->lo = 0;
    req->hi = 0;
    req->g = 0.0;
    return;
  }
  if (p >= 1.0) {
    req->lo = B - 1;
    req->hi = B - 1;
    req->g = 0.0;
    return;
  }
  /* Hyndman & Fan type 7 linear quantile matching scipy.stats.quantile 1.18. */
  double jg = p * (double)B + (1.0 - p);
  double fl = floor(jg);
  int64_t j = (int64_t)fl - 1;
  req->g = (j < 0) ? 0.0 : (jg - fl);
  req->lo = j < 0 ? 0 : (j >= B ? B - 1 : j);
  req->hi = (j + 1) < 0 ? 0 : ((j + 1) >= B ? B - 1 : (j + 1));
}

/* Evaluate up to 4 Hyndman-Fan type 7 quantiles in O(B) time via ordered selection. */
static void eval_quantiles_linear(double* buf, int64_t B, quantile_req_t* reqs, int count) {
  /* Insertion-sort the <= 4 requests by ascending `lo` so each select narrows [left, B - 1]. */
  for (int i = 1; i < count; ++i) {
    quantile_req_t key = reqs[i];
    int j = i - 1;
    while (j >= 0 && reqs[j].lo > key.lo) {
      reqs[j + 1] = reqs[j];
      --j;
    }
    reqs[j + 1] = key;
  }

  int64_t left = 0;
  int64_t last_lo = -1;
  for (int i = 0; i < count; ++i) {
    if (reqs[i].lo < 0) {
      *reqs[i].dst = NAN;
      continue;
    }
    int64_t lo = reqs[i].lo;
    int64_t hi = reqs[i].hi;
    if (lo != last_lo) {
      select_kth(buf, left, B - 1, lo);
      last_lo = lo;
      left = lo + 1;
    }
    double v_lo = buf[lo];
    if (hi == lo) {
      *reqs[i].dst = v_lo;
    } else {
      /* Since buf[lo+1..B-1] holds the exact multiset ordered[lo+1..B-1], min is ordered[hi]. */
      double v_hi = buf[hi];
      for (int64_t m = hi + 1; m < B; ++m) {
        if (buf[m] < v_hi) v_hi = buf[m];
      }
      *reqs[i].dst = (1.0 - reqs[i].g) * v_lo + reqs[i].g * v_hi;
    }
  }
}

static inline double corr_from_5sums(double sx, double sy, double sxx, double syy, double sxy,
                                     double inv_n) {
  double dx = sxx - sx * sx * inv_n;
  double dy = syy - sy * sy * inv_n;
  if (!(dx > 0.0 && dy > 0.0)) return 0.0;
  double r = (sxy - sx * sy * inv_n) / sqrt(dx * dy);
  if (r > 1.0) return 1.0;
  if (r < -1.0) return -1.0;
  return r;
}

gb_status_t gb_correlation_from_sums(const double* GB_RESTRICT sums, int64_t count, int64_t n,
                                     double* GB_RESTRICT out) {
  if (!sums || !out || count <= 0 || n < 2) return GB_ERR_INVALID_ARG;
  double inv_n = 1.0 / (double)n;
  for (int64_t i = 0; i < count; ++i) {
    const double* s = sums + 5 * (size_t)i;
    out[i] = corr_from_5sums(s[0], s[1], s[2], s[3], s[4], inv_n);
  }
  return GB_OK;
}

gb_status_t gb_jackknife_correlation(const float* GB_RESTRICT F, int64_t n,
                                     double* GB_RESTRICT out) {
  if (!F || !out || n < 3) return GB_ERR_INVALID_ARG;

  /* Center in a first O(n) pass to avoid catastrophic cancellation on uncentered inputs. */
  double mx = 0.0, my = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    mx += (double)F[2 * (size_t)i];
    my += (double)F[2 * (size_t)i + 1];
  }
  mx /= (double)n;
  my /= (double)n;

  double total[5] = {0.0};
  for (int64_t i = 0; i < n; ++i) {
    double x = (double)F[2 * (size_t)i] - mx;
    double y = (double)F[2 * (size_t)i + 1] - my;
    total[0] += x;
    total[1] += y;
    total[2] += x * x;
    total[3] += y * y;
    total[4] += x * y;
  }

  double inv_m = 1.0 / (double)(n - 1);
  for (int64_t i = 0; i < n; ++i) {
    double x = (double)F[2 * (size_t)i] - mx;
    double y = (double)F[2 * (size_t)i + 1] - my;
    out[i] = corr_from_5sums(total[0] - x, total[1] - y, total[2] - x * x, total[3] - y * y,
                             total[4] - x * y, inv_m);
  }
  return GB_OK;
}

static double bca_corrected_prob(double z0, double a, double z_k) {
  double num = z0 + z_k;
  double den = 1.0 - a * num;
  if (den <= 0.0) return (num >= 0.0) ? 1.0 : 0.0;
  return normal_cdf(z0 + num / den);
}

gb_status_t gb_intervals_from_replicates(const double* replicates, int64_t B, double theta,
                                         const double* jackknife, int64_t n, double alpha,
                                         double out_std[2], double out_pct[2],
                                         double out_bca[2]) {
  if (!replicates || B < 2 || !isfinite(theta) || !(alpha > 0.0 && alpha < 1.0)) {
    return GB_ERR_INVALID_ARG;
  }
  if (out_bca && (!jackknife || n < 2)) return GB_ERR_INVALID_ARG;

  /* Single O(B) pass validates finiteness and gathers mean + BCa lt/le counts. */
  double mean = 0.0;
  int64_t lt = 0, le = 0;
  for (int64_t b = 0; b < B; ++b) {
    double v = replicates[b];
    if (!isfinite(v)) return GB_ERR_INVALID_ARG;
    mean += v;
    if (v < theta) ++lt;
    if (v <= theta) ++le;
  }
  mean /= (double)B;

  if (out_bca) {
    for (int64_t i = 0; i < n; ++i) {
      if (!isfinite(jackknife[i])) return GB_ERR_INVALID_ARG;
    }
  }

  /* Standard (normal) interval: theta +/- z_{1 - alpha/2} * se_boot (ddof = 1). */
  if (out_std) {
    double ss = 0.0;
    for (int64_t b = 0; b < B; ++b) {
      double d = replicates[b] - mean;
      ss += d * d;
    }
    double se = sqrt(ss / (double)(B - 1));
    double z_hi = normal_ppf(1.0 - 0.5 * alpha);
    out_std[0] = theta - z_hi * se;
    out_std[1] = theta + z_hi * se;
  }

  if (!out_pct && !out_bca) return GB_OK;

  quantile_req_t reqs[4];
  int nreqs = 0;

  if (out_pct) {
    init_quantile_req(&reqs[nreqs++], B, 0.5 * alpha, &out_pct[0]);
    init_quantile_req(&reqs[nreqs++], B, 1.0 - 0.5 * alpha, &out_pct[1]);
  }

  /* BCa interval (Efron & Tibshirani 1993, eq. 14.15; tie-averaged p0 as in SciPy). */
  if (out_bca) {
    double p0 = (double)(lt + le) / (2.0 * (double)B);
    double a1, a2;
    if (p0 <= 0.0) {
      a1 = a2 = 0.0;
    } else if (p0 >= 1.0) {
      a1 = a2 = 1.0;
    } else {
      double z0 = normal_ppf(p0);
      double jmean = 0.0;
      for (int64_t i = 0; i < n; ++i) jmean += jackknife[i];
      jmean /= (double)n;

      /* Scale deviations by max |d_i| to prevent overflow/underflow in sum2^1.5. */
      double max_d = 0.0;
      for (int64_t i = 0; i < n; ++i) {
        double ad = fabs(jmean - jackknife[i]);
        if (ad > max_d) max_d = ad;
      }

      double a = 0.0;
      if (max_d > 0.0) {
        double sum2 = 0.0, sum3 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
          double u = (jmean - jackknife[i]) / max_d;
          double u2 = u * u;
          sum2 += u2;
          sum3 += u2 * u;
        }
        a = sum3 / (6.0 * sum2 * sqrt(sum2));
      }

      double z_lo = normal_ppf(0.5 * alpha);
      a1 = bca_corrected_prob(z0, a, z_lo);
      a2 = bca_corrected_prob(z0, a, -z_lo);
    }
    init_quantile_req(&reqs[nreqs++], B, a1, &out_bca[0]);
    init_quantile_req(&reqs[nreqs++], B, a2, &out_bca[1]);
  }

  double* buf = (double*)malloc((size_t)B * sizeof(double));
  if (!buf) return GB_ERR_ALLOC;
  memcpy(buf, replicates, (size_t)B * sizeof(double));
  eval_quantiles_linear(buf, B, reqs, nreqs);
  free(buf);
  return GB_OK;
}
