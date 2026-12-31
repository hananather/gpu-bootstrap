/*
 * Exact statistical estimators and confidence intervals in C11.
 *
 * Implements correlation from 5 sufficient sums, O(n) leave-one-out jackknife,
 * Hyndman-Fan type 7 linear quantiles (matching SciPy 1.18), and standard,
 * percentile, and BCa confidence intervals (Efron & Tibshirani 1993).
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

static int cmp_double(const void* a, const void* b) {
  double x = *(const double*)a;
  double y = *(const double*)b;
  return (x > y) - (x < y);
}

/* Hyndman & Fan type 7 linear quantile matching scipy.stats.quantile 1.18. */
static double sorted_quantile(const double* ordered, int64_t B, double p) {
  if (p <= 0.0) return ordered[0];
  if (p >= 1.0) return ordered[B - 1];
  double jg = p * (double)B + (1.0 - p);
  double fl = floor(jg);
  int64_t j = (int64_t)fl - 1;
  double g = (j < 0) ? 0.0 : (jg - fl);
  int64_t lo = j < 0 ? 0 : (j >= B ? B - 1 : j);
  int64_t hi = (j + 1) < 0 ? 0 : ((j + 1) >= B ? B - 1 : (j + 1));
  return (1.0 - g) * ordered[lo] + g * ordered[hi];
}

void gb_correlation_from_sums(const double* sums, int64_t count, int64_t n, double* out) {
  double inv_n = 1.0 / (double)n;
  for (int64_t i = 0; i < count; ++i) {
    const double* s = sums + 5 * i;
    double sx = s[0], sy = s[1], sxx = s[2], syy = s[3], sxy = s[4];
    double dx = sxx - sx * sx * inv_n;
    double dy = syy - sy * sy * inv_n;
    double num = sxy - sx * sy * inv_n;
    double den = sqrt(dx * dy);
    out[i] = (den > 0.0) ? (num / den) : 0.0;
  }
}

void gb_jackknife_correlation(const float* F, int64_t n, double* out) {
  double total[5] = {0.0};
  for (int64_t i = 0; i < n; ++i) {
    double x = (double)F[2 * i];
    double y = (double)F[2 * i + 1];
    total[0] += x;
    total[1] += y;
    total[2] += x * x;
    total[3] += y * y;
    total[4] += x * y;
  }
  double inv_m = 1.0 / (double)(n - 1);
  for (int64_t i = 0; i < n; ++i) {
    double x = (double)F[2 * i];
    double y = (double)F[2 * i + 1];
    double sx = total[0] - x;
    double sy = total[1] - y;
    double sxx = total[2] - x * x;
    double syy = total[3] - y * y;
    double sxy = total[4] - x * y;
    double dx = sxx - sx * sx * inv_m;
    double dy = syy - sy * sy * inv_m;
    double num = sxy - sx * sy * inv_m;
    out[i] = num / sqrt(dx * dy);
  }
}

int gb_intervals_from_replicates(const double* replicates, int64_t B, double theta,
                                 const double* jackknife, int64_t n, double alpha,
                                 double out_std[2], double out_pct[2], double out_bca[2]) {
  if (!replicates || B < 2 || alpha <= 0.0 || alpha >= 1.0) return GB_ERR_INVALID_ARG;

  double* ordered = (double*)malloc((size_t)B * sizeof(double));
  if (!ordered) return GB_ERR_ALLOC;
  memcpy(ordered, replicates, (size_t)B * sizeof(double));
  qsort(ordered, (size_t)B, sizeof(double), cmp_double);

  /* Standard (normal) interval: theta +/- z_{1 - alpha/2} * se_boot (ddof = 1). */
  double mean = 0.0;
  for (int64_t b = 0; b < B; ++b) mean += ordered[b];
  mean /= (double)B;
  double ss = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    double d = ordered[b] - mean;
    ss += d * d;
  }
  double se = sqrt(ss / (double)(B - 1));
  double z_hi = normal_ppf(1.0 - 0.5 * alpha);
  if (out_std) {
    out_std[0] = theta - z_hi * se;
    out_std[1] = theta + z_hi * se;
  }

  /* Percentile interval. */
  if (out_pct) {
    out_pct[0] = sorted_quantile(ordered, B, 0.5 * alpha);
    out_pct[1] = sorted_quantile(ordered, B, 1.0 - 0.5 * alpha);
  }

  /* BCa interval (Efron & Tibshirani 1993, eq. 14.15; tie-averaged p0 as in SciPy). */
  if (out_bca && jackknife && n >= 2) {
    int64_t lt = 0, le = 0;
    for (int64_t b = 0; b < B; ++b) {
      if (ordered[b] < theta) ++lt;
      if (ordered[b] <= theta) ++le;
    }
    double p0 = (double)(lt + le) / (2.0 * (double)B);
    double z0 = normal_ppf(p0);

    double jmean = 0.0;
    for (int64_t i = 0; i < n; ++i) jmean += jackknife[i];
    jmean /= (double)n;
    double sum2 = 0.0, sum3 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      double d = jmean - jackknife[i];
      double d2 = d * d;
      sum2 += d2;
      sum3 += d2 * d;
    }
    double a = sum3 / (6.0 * pow(sum2, 1.5));
    double z_lo = normal_ppf(0.5 * alpha);
    double a1 = normal_cdf(z0 + (z0 + z_lo) / (1.0 - a * (z0 + z_lo)));
    double a2 = normal_cdf(z0 + (z0 - z_lo) / (1.0 - a * (z0 - z_lo)));
    out_bca[0] = sorted_quantile(ordered, B, a1);
    out_bca[1] = sorted_quantile(ordered, B, a2);
  }

  free(ordered);
  return GB_OK;
}
