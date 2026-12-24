/* _kernel.c - hidden Markov models on forests: message passing, Gibbs samplers, EM.
 *
 * One data structure covers every experiment of chapters 16-18: a FOREST of n nodes.
 * par[i] < i is the parent of node i, or -1 for a root.  N sequences of length T are a forest
 * in which every node has one child; a wavelet quad-tree is a forest in which it has four.
 *
 *     z_i | z_par(i) = j ~ Pi[j]         z_root ~ pi0
 *     y_i | z_i = k      ~ N(mu_k, sig2_k)                       (NaN = not observed)
 *     w_ic | z_i = k     ~ N(ra_k t_ic, rs2_k),  c = 1..C        (optional regression emission)
 *
 * Every algorithm starts with the same UPWARD PASS (children to parents),
 *
 *     B_i(k) = p(y_i | z_i = k) prod_{c in children(i)} sum_l Pi[k,l] B_c(l),
 *
 * and differs in what it does on the way DOWN:
 *
 *     Gibbs / stochastic EM   draw z_i from Pi[z_par(i), .] B_i
 *     EM                      average: posterior marginals and expected transition counts
 *     hard EM                 maximise: the most probable configuration (Viterbi)
 *
 * and in what it does with the parameters afterwards: draw them from their conditional posterior
 * (Gibbs) or move to its mode (the EM family).
 *
 * Reproducibility.  exp, log, log-gamma and cosine are implemented here with IEEE additions,
 * multiplications and divisions only, no reduction is reordered, and the file is compiled
 * without -ffast-math and without contraction to FMA.  A run is therefore bit-identical for
 * every compiler, optimisation level and vector width (tests/test_stochastic.py checks this).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define INL static inline __attribute__((always_inline))
#define TINY 1e-300
#define KMAX 64                    /* largest number of states */
#define LOG2PI 1.8378770664093454836

/* ============================================================ deterministic elementary functions */
typedef union { double d; uint64_t u; int64_t i; } bits;

/* exp(x), about 1 ulp; 0 below -708.  Branch-free so that loops over it vectorise. */
INL double x_exp(double x)
{
    const double c = x < -708.0 ? -708.0 : (x > 709.0 ? 709.0 : x);
    bits t;
    t.d = c * 1.4426950408889634074 + 6755399441055744.0;             /* nearest integer in the low bits */
    const double k = t.d - 6755399441055744.0;
    const double r = (c - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    double p = 1.0 / 6227020800.0;                                     /* Taylor, |r| <= 0.3466 */
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    t.u = (t.u + 1023u) << 52;
    return x < -708.0 ? 0.0 : p * t.d;
}

/* log(x) for x > 0, about 1 ulp. */
INL double x_log(double x)
{
    bits b;
    b.d = x;
    const uint64_t adj = b.u - 0x3FE6A09E667F3BCDull;                  /* mantissa into [sqrt(1/2), sqrt(2)) */
    const int64_t e = (int64_t)adj >> 52;
    b.u -= (uint64_t)e << 52;
    const double f = b.d - 1.0, s = f / (2.0 + f), z = s * s, ed = (double)e;
    double p = 2.0 / 25.0;
    p = p * z + 2.0 / 23.0;
    p = p * z + 2.0 / 21.0;
    p = p * z + 2.0 / 19.0;
    p = p * z + 2.0 / 17.0;
    p = p * z + 2.0 / 15.0;
    p = p * z + 2.0 / 13.0;
    p = p * z + 2.0 / 11.0;
    p = p * z + 2.0 / 9.0;
    p = p * z + 2.0 / 7.0;
    p = p * z + 2.0 / 5.0;
    p = p * z + 2.0 / 3.0;
    return ed * 6.93147180369123816490e-01 + (2.0 * s + (s * z * p + ed * 1.90821492927058770002e-10));
}

static double x_lgamma(double x)                                       /* x > 0: shift to x >= 10, Stirling */
{
    double shift = 1.0, extra = 0.0;
    while (x < 10.0) {
        shift *= x;
        if (shift < 1e-250) { extra += x_log(shift); shift = 1.0; }
        x += 1.0;
    }
    const double z = 1.0 / (x * x);
    double p = -691.0 / 360360.0;
    p = p * z + 1.0 / 1188.0;
    p = p * z - 1.0 / 1680.0;
    p = p * z + 1.0 / 1260.0;
    p = p * z - 1.0 / 360.0;
    p = p * z + 1.0 / 12.0;
    return (x - 0.5) * x_log(x) - x + 0.91893853320467274178 + p / x - x_log(shift) - extra;
}

static double x_cos2pi(double u)                                       /* cos(2 pi u), 0 <= u <= 1 */
{
    const int j = (int)(4.0 * u + 0.5);
    const double a = 6.28318530717958647693 * (u - 0.25 * j), z = a * a;
    double c = 1.0 / 20922789888000.0, s = -1.0 / 1307674368000.0;
    c = c * z - 1.0 / 87178291200.0;  s = s * z + 1.0 / 6227020800.0;
    c = c * z + 1.0 / 479001600.0;    s = s * z - 1.0 / 39916800.0;
    c = c * z - 1.0 / 3628800.0;      s = s * z + 1.0 / 362880.0;
    c = c * z + 1.0 / 40320.0;        s = s * z - 1.0 / 5040.0;
    c = c * z - 1.0 / 720.0;          s = s * z + 1.0 / 120.0;
    c = c * z + 1.0 / 24.0;           s = s * z - 1.0 / 6.0;
    c = c * z - 0.5;                  s = s * z + 1.0;
    c = c * z + 1.0;                  s = s * a;
    switch (j & 3) { case 0: return c; case 1: return -s; case 2: return -c; default: return s; }
}

/* ================================================================================ random numbers
 * kind 0: xoshiro256++ (Blackman & Vigna), period 2^256 - 1, seeded by splitmix64 from (seed, stream)
 * kind 1: MINSTD, the portable generator of the repository (dwt_hdphmm/rng.py), for parity tests
 * Normal, gamma, beta and Dirichlet variates follow dwt_hdphmm/rng.py step by step.            */
typedef struct { uint64_t s[4]; int64_t kind; int64_t n; } rng_t;

INL uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t splitmix(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void rng_seed(rng_t *r, int64_t seed, int64_t stream, int64_t kind)
{
    memset(r, 0, sizeof *r);
    r->kind = kind;
    if (kind == 1) {
        r->s[0] = (uint64_t)(seed % 2147483647);
        if (r->s[0] == 0) r->s[0] = 1;
        return;
    }
    uint64_t a = (uint64_t)seed, b = (uint64_t)stream ^ 0xD1B54A32D192ED03ull;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix(&a) ^ rotl(splitmix(&b), 17);
}

INL double runif(rng_t *r)
{
    r->n++;
    if (r->kind == 1) {
        r->s[0] = (r->s[0] * 48271u) % 2147483647u;
        return (double)r->s[0] / 2147483647.0;
    }
    uint64_t *s = r->s;
    const uint64_t out = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return ((double)(out >> 12) + 0.5) * 2.220446049250313080847e-16;  /* (0, 1), 52 bits */
}

static double rnorm(rng_t *r)
{
    const double u1 = runif(r), u2 = runif(r);
    return sqrt(-2.0 * x_log(u1)) * x_cos2pi(u2);
}

static double rlgamma(rng_t *r, double a)                              /* log of a Gamma(a, 1) variate */
{
    if (a < 1.0) {
        const double lg = rlgamma(r, a + 1.0);
        return lg + x_log(runif(r)) / a;
    }
    const double d = a - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        const double x = rnorm(r);
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        const double u = runif(r), lv = x_log(v);
        if (x_log(u) < 0.5 * x * x + d - d * v + d * lv) return x_log(d * v);
    }
}

static double rbeta(rng_t *r, double a, double b)
{
    const double la = rlgamma(r, a > TINY ? a : TINY), lb = rlgamma(r, b > TINY ? b : TINY), d = lb - la;
    return d < 700.0 ? 1.0 / (1.0 + x_exp(d)) : x_exp(-d);
}

static void rdirichlet(rng_t *r, const double *a, int64_t K, double *w)
{
    double mx = -1e308, s = 0.0;
    for (int64_t k = 0; k < K; k++) {
        w[k] = rlgamma(r, a[k] > 1e-10 ? a[k] : 1e-10);
        if (w[k] > mx) mx = w[k];
    }
    for (int64_t k = 0; k < K; k++) { w[k] = x_exp(w[k] - mx); s += w[k]; }
    for (int64_t k = 0; k < K; k++) w[k] /= s;
}

void fill_uniform(rng_t *r, int64_t n, double *x) { for (int64_t i = 0; i < n; i++) x[i] = runif(r); }
void fill_normal(rng_t *r, int64_t n, double *x) { for (int64_t i = 0; i < n; i++) x[i] = rnorm(r); }
void fill_gamma(rng_t *r, double a, int64_t n, double *x) { for (int64_t i = 0; i < n; i++) x[i] = x_exp(rlgamma(r, a)); }
void fill_dirichlet(rng_t *r, const double *a, int64_t K, int64_t n, double *x)
{
    for (int64_t i = 0; i < n; i++) rdirichlet(r, a, K, x + i * K);
}
void eval_math(int64_t what, int64_t n, const double *x, double *y)
{
    for (int64_t i = 0; i < n; i++)
        y[i] = what == 0 ? x_exp(x[i]) : what == 1 ? x_log(x[i]) : what == 2 ? x_lgamma(x[i]) : x_cos2pi(x[i]);
}

/* ================================================================================ configuration */
typedef struct {
    int64_t n;            /* nodes */
    int64_t K;            /* states (truncation); capacity for the exact-HDP samplers */
    int64_t sweeps, burn, thin;
    int64_t update;       /* gibbs_run: 0 blocked (upward-downward), 1 single-site */
    int64_t trans_prior;  /* 0 HDP (weak limit), 1 finite Dirichlet(c_dir) on every row */
    int64_t sticky;       /* 1: self-transition bias rho is part of the model and sampled */
    int64_t fix_hyper;    /* 1: S, rho, gamma stay at their initial values */
    int64_t leaf;         /* > 0: number C of regression observations per leaf node */
    int64_t ktrue;        /* > 0: record purity error and merge pattern against z_true (labels 0..ktrue-1) */
    int64_t stop;         /* 1: stop at the first sweep with purity error < stop_err */
    int64_t kout;         /* states stored per kept draw */
    double m0, k0, a0, b0;            /* NIG prior of (mu, sigma2) */
    double r0, l0, c0, d0;            /* NIG prior of the regression (ra, rs2) */
    double a_S, b_S, a_g, b_g;        /* Gamma priors of S = alpha + kappa and gamma (shape, rate) */
    double a_rho, b_rho;              /* Beta prior of rho = kappa / (alpha + kappa) */
    double c_dir;                     /* concentration of the finite Dirichlet rows */
    double stop_err;
} cfg_t;

/* ==================================================================================== forest HMM
 * Internal arrays are padded to KP = 4 ceil(K / 4) states; padded states have probability 0.     */
#define PAD(K) (((K) + 3) / 4 * 4)

#define DISPATCH(KP, CALL)                                                                             \
    switch (KP) {                                                                                      \
        case 4: CALL(4); break;   case 8: CALL(8); break;    case 12: CALL(12); break;                 \
        case 16: CALL(16); break; case 20: CALL(20); break;  case 24: CALL(24); break;                 \
        default: CALL(KP); break;                                                                      \
    }

INL double hsum(const int KP, const double *x)                         /* four fixed lanes */
{
    double a[4] = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < KP; k += 4)
        for (int j = 0; j < 4; j++) a[j] += x[k + j];
    return (a[0] + a[1]) + (a[2] + a[3]);
}

INL double hmax(const int KP, const double *x)
{
    double a[4] = {x[0], x[1], x[2], x[3]};
    for (int k = 4; k < KP; k += 4)
        for (int j = 0; j < 4; j++) a[j] = x[k + j] > a[j] ? x[k + j] : a[j];
    const double p = a[0] > a[1] ? a[0] : a[1], q = a[2] > a[3] ? a[2] : a[3];
    return p > q ? p : q;
}

typedef struct {                                                       /* padded parameters */
    int64_t K, KP;
    double *Pi, *PiT, *pi0;                                            /* KP x KP rows, its transpose, KP */
    double *mu, *c, *h;                                                /* log N(y) = c - h (y - mu)^2 */
    double *ra, *cl, *hl;                                              /* leaf: cl - hl (sww - 2 ra stw + ra^2 stt) */
} par_t;

static par_t *par_new(int64_t K)
{
    const int64_t KP = PAD(K);
    par_t *p = calloc(1, sizeof *p);
    p->K = K; p->KP = KP;
    double *m = aligned_alloc(64, (size_t)((2 * KP * KP + 7 * KP) * 8 + 63) / 64 * 64);
    memset(m, 0, (size_t)(2 * KP * KP + 7 * KP) * 8);
    p->Pi = m; p->PiT = m + KP * KP;
    m += 2 * KP * KP;
    p->pi0 = m; p->mu = m + KP; p->c = m + 2 * KP; p->h = m + 3 * KP;
    p->ra = m + 4 * KP; p->cl = m + 5 * KP; p->hl = m + 6 * KP;
    return p;
}

static void par_free(par_t *p) { free(p->Pi); free(p); }

static void par_set(par_t *p, const double *pi0, const double *Pi, const double *mu, const double *sig2,
                    const double *ra, const double *rs2, int64_t C, double temp)
{
    const int64_t K = p->K, KP = p->KP;
    for (int64_t j = 0; j < K; j++) {
        p->pi0[j] = pi0[j];
        for (int64_t k = 0; k < K; k++) { p->Pi[j * KP + k] = Pi[j * K + k]; p->PiT[k * KP + j] = Pi[j * K + k]; }
        p->mu[j] = mu[j];
        p->c[j] = -0.5 * temp * (LOG2PI + x_log(sig2[j]));
        p->h[j] = 0.5 * temp / sig2[j];
        if (C > 0) {
            p->ra[j] = ra[j];
            p->cl[j] = -0.5 * temp * (double)C * (LOG2PI + x_log(rs2[j]));
            p->hl[j] = 0.5 * temp / rs2[j];
        }
    }
    for (int64_t j = K; j < KP; j++) p->c[j] = p->cl[j] = -1e30;       /* padded states: likelihood 0 */
}

/* Likelihood of every node, scaled to maximum 1, into B (n x KP); returns the sum of the log scales. */
INL double emit_(const int KP, int64_t n, const double *y, const double *stt, const double *stw,
                 const double *sww, int64_t C, const par_t *p, double *restrict B)
{
    if (KP < 4 || KP > KMAX) __builtin_unreachable();
    const double *restrict mu = p->mu, *restrict c = p->c, *restrict h = p->h;
    const double *restrict ra = p->ra, *restrict cl = p->cl, *restrict hl = p->hl;
    double off = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double *restrict b = B + i * KP;
        double l[KMAX];
        const int has_y = y[i] == y[i], has_leaf = C > 0 && sww[i] == sww[i];
        if (!has_y && !has_leaf) {
            for (int k = 0; k < KP; k++) b[k] = k < p->K ? 1.0 : 0.0;
            continue;
        }
        if (has_y) for (int k = 0; k < KP; k++) { const double d = y[i] - mu[k]; l[k] = c[k] - h[k] * d * d; }
        else       for (int k = 0; k < KP; k++) l[k] = 0.0;
        if (has_leaf)
            for (int k = 0; k < KP; k++)
                l[k] += cl[k] - hl[k] * (sww[i] - 2.0 * ra[k] * stw[i] + ra[k] * ra[k] * stt[i]);
        const double mx = hmax(KP, l);
        for (int k = 0; k < KP; k++) b[k] = x_exp(l[k] - mx);
        off += mx;
    }
    return off;
}

/* Upward pass in place on B; U (optional) keeps the messages u_i(k) = sum_l Pi[k,l] B_i(l).
 * Returns the log of the normaliser; tree_ll (optional) accumulates it per tree.                 */
INL double up_(const int KP, int64_t n, const int32_t *par, const par_t *p, double *restrict B, double *restrict U,
               const int32_t *tree, double *tree_ll)
{
    if (KP < 4 || KP > KMAX) __builtin_unreachable();
    const double *restrict PiT = p->PiT;
    double ll = 0.0, prod = 1.0;
    for (int64_t i = n - 1; i >= 0; i--) {
        double *restrict b = B + i * KP;
        double s = hsum(KP, b);
        const double inv = 1.0 / s;
        for (int k = 0; k < KP; k++) b[k] *= inv;
        if (par[i] >= 0) {
            double u[KMAX];
            for (int k = 0; k < KP; k++) u[k] = TINY;
            for (int l = 0; l < KP; l++) {
                const double bl = b[l], *restrict col = PiT + l * KP;
                for (int k = 0; k < KP; k++) u[k] += col[k] * bl;
            }
            double *restrict bp = B + (int64_t)par[i] * KP;
            for (int k = 0; k < KP; k++) bp[k] *= u[k];
            if (U) memcpy(U + i * KP, u, KP * sizeof(double));
        } else {
            double w[KMAX];
            for (int k = 0; k < KP; k++) w[k] = p->pi0[k] * b[k];
            s *= hsum(KP, w) + TINY;
        }
        if (tree_ll) tree_ll[tree[i]] += x_log(s);
        prod *= s;
        if (prod < 1e-200 || prod > 1e200) { ll += x_log(prod); prod = 1.0; }
    }
    return ll + x_log(prod);
}

INL int pick(const int KP, const double *restrict w, double u)         /* inverse CDF, as rng.categorical */
{
    double c[KMAX], s = 0.0;
    for (int k = 0; k < KP; k++) { s += w[k]; c[k] = s; }
    const double thr = u * s;
    int idx = 0;
    for (int k = 0; k < KP; k++) idx += c[k] < thr;
    return idx < KP ? idx : KP - 1;
}

INL void down_draw_(const int KP, int64_t n, const int32_t *par, const par_t *p, const double *restrict B,
                    rng_t *r, int32_t *z)
{
    if (KP < 4 || KP > KMAX) __builtin_unreachable();
    for (int64_t i = 0; i < n; i++) {
        const double *restrict row = par[i] < 0 ? p->pi0 : p->Pi + (int64_t)z[par[i]] * KP, *restrict b = B + i * KP;
        double w[KMAX];
        for (int k = 0; k < KP; k++) w[k] = row[k] * b[k];
        int k = pick(KP, w, runif(r));
        z[i] = k < p->K ? k : (int32_t)p->K - 1;
    }
}

/* Smoothing: posterior marginals G (n x KP) and expected transition counts X (KP x KP).           */
INL void down_smooth_(const int KP, int64_t n, const int32_t *par, const par_t *p, const double *restrict B,
                      const double *restrict U, double *restrict G, double *restrict X)
{
    if (KP < 4 || KP > KMAX) __builtin_unreachable();
    memset(X, 0, (size_t)KP * KP * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        const double *restrict b = B + i * KP;
        double *restrict g = G + i * KP;
        if (par[i] < 0) {
            for (int k = 0; k < KP; k++) g[k] = p->pi0[k] * b[k];
            const double s = 1.0 / (hsum(KP, g) + TINY);
            for (int k = 0; k < KP; k++) g[k] *= s;
            continue;
        }
        const double *restrict gp = G + (int64_t)par[i] * KP, *restrict u = U + i * KP;
        double v[KMAX];
        for (int k = 0; k < KP; k++) v[k] = 0.0;
        for (int j = 0; j < KP; j++) {
            const double rj = gp[j] / u[j], *restrict row = p->Pi + j * KP;
            double *restrict x = X + j * KP;
            for (int k = 0; k < KP; k++) { v[k] += rj * row[k]; x[k] += rj * b[k]; }
        }
        for (int k = 0; k < KP; k++) g[k] = v[k] * b[k];
    }
    for (int j = 0; j < KP * KP; j++) X[j] *= p->Pi[j];
}

static double forest_emit(int64_t n, const double *y, const double *stt, const double *stw, const double *sww,
                          int64_t C, const par_t *p, double *B)
{
    double r = 0.0;
#define CALL(X) r = emit_(X, n, y, stt, stw, sww, C, p, B)
    DISPATCH((int)p->KP, CALL)
#undef CALL
    return r;
}

static double forest_up(int64_t n, const int32_t *par, const par_t *p, double *B, double *U, const int32_t *tree,
                        double *tree_ll)
{
    double r = 0.0;
#define CALL(X) r = up_(X, n, par, p, B, U, tree, tree_ll)
    DISPATCH((int)p->KP, CALL)
#undef CALL
    return r;
}

static void forest_draw(int64_t n, const int32_t *par, const par_t *p, const double *B, rng_t *r, int32_t *z)
{
#define CALL(X) down_draw_(X, n, par, p, B, r, z)
    DISPATCH((int)p->KP, CALL)
#undef CALL
}

static void forest_smooth(int64_t n, const int32_t *par, const par_t *p, const double *B, const double *U, double *G,
                          double *X)
{
#define CALL(A) down_smooth_(A, n, par, p, B, U, G, X)
    DISPATCH((int)p->KP, CALL)
#undef CALL
}

/* Most probable configuration (max-product); returns its joint log score. */
static double forest_viterbi(int64_t n, const int32_t *par, const double *y, const double *stt, const double *stw,
                             const double *sww, int64_t C, const par_t *p, int32_t *z)
{
    const int K = (int)p->K, KP = (int)p->KP;
    double *D = malloc((size_t)(n * K) * sizeof(double)), lp[KMAX * KMAX], l0[KMAX];
    int32_t *A = malloc((size_t)(n * K) * sizeof(int32_t));
    double score = 0.0;
    for (int j = 0; j < K; j++) {
        l0[j] = x_log(p->pi0[j] + TINY);
        for (int k = 0; k < K; k++) lp[j * KP + k] = x_log(p->Pi[j * KP + k] + TINY);
    }
    for (int64_t i = 0; i < n; i++)
        for (int k = 0; k < K; k++) {
            double l = 0.0;
            if (y[i] == y[i]) l += p->c[k] - p->h[k] * (y[i] - p->mu[k]) * (y[i] - p->mu[k]);
            if (C > 0 && sww[i] == sww[i])
                l += p->cl[k] - p->hl[k] * (sww[i] - 2.0 * p->ra[k] * stw[i] + p->ra[k] * p->ra[k] * stt[i]);
            D[i * K + k] = l;
        }
    for (int64_t i = n - 1; i >= 0; i--)
        if (par[i] >= 0)
            for (int j = 0; j < K; j++) {
                double best = -1e308; int arg = 0;
                for (int k = 0; k < K; k++) {
                    const double v = lp[j * KP + k] + D[i * K + k];
                    if (v > best) { best = v; arg = k; }
                }
                D[(int64_t)par[i] * K + j] += best;
                A[i * K + j] = arg;
            }
    for (int64_t i = 0; i < n; i++) {
        if (par[i] >= 0) { z[i] = A[i * K + z[par[i]]]; continue; }
        double best = -1e308;
        for (int k = 0; k < K; k++) if (l0[k] + D[i * K + k] > best) { best = l0[k] + D[i * K + k]; z[i] = k; }
        score += best;
    }
    free(D); free(A);
    return score;
}

/* =============================================================================== counts, tables */
static void count_transitions(int64_t n, const int32_t *par, const int32_t *z, int64_t K, double *n0, double *nn)
{
    memset(n0, 0, (size_t)K * sizeof(double));
    memset(nn, 0, (size_t)(K * K) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        if (par[i] < 0) n0[z[i]] += 1.0;
        else nn[(int64_t)z[par[i]] * K + z[i]] += 1.0;
    }
}

/* Chinese-restaurant-table counts m (row 0 = initial restaurant, row 1 + j = state j), one uniform per
 * customer; restaurant r serves dish k with concentration S beta_k (r = 0) or
 * S ((1 - rho) beta_k + rho 1[k = j]).                                                             */
static void draw_tables(rng_t *r, int64_t K, const double *n0, const double *nn, double S, double rho,
                        const double *beta, double *m)
{
    for (int64_t row = 0; row <= K; row++)
        for (int64_t k = 0; k < K; k++) {
            const int64_t cnt = (int64_t)(row == 0 ? n0[k] : nn[(row - 1) * K + k]);
            double c = S * beta[k];
            if (row > 0) c = S * ((1.0 - rho) * beta[k] + (row - 1 == k ? rho : 0.0));
            if (c < TINY) c = TINY;
            double t = 0.0;
            for (int64_t i = 0; i < cnt; i++) if (runif(r) < c / (c + (double)i)) t += 1.0;
            m[row * K + k] = t;
        }
}

/* S | tables: one Beta / Bernoulli pair per non-empty restaurant (Teh et al. 2006, App. A) */
static double draw_S(rng_t *r, double S, int64_t K, const double *n0, const double *nn, double m_total, double a,
                     double b)
{
    double slw = 0.0, ss = 0.0;
    for (int64_t row = 0; row <= K; row++) {
        double nr = 0.0;
        for (int64_t k = 0; k < K; k++) nr += row == 0 ? n0[k] : nn[(row - 1) * K + k];
        if (nr <= 0.0) continue;
        const double w = rbeta(r, S + 1.0, nr);
        slw += x_log(w > TINY ? w : TINY);
        if (runif(r) < nr / (nr + S)) ss += 1.0;
    }
    return x_exp(rlgamma(r, a + m_total - ss)) / (b - slw);
}

/* log p(log gamma | tables per dish) in the weak limit, beta integrated out */
static double lg_gamma_post(double x, int64_t K, const double *mk, double M, double a, double b)
{
    const double g = x_exp(x), gk = g / (double)K, l0 = x_lgamma(gk);
    double v = a * x - b * g + x_lgamma(g) - x_lgamma(g + M);
    for (int64_t k = 0; k < K; k++) if (mk[k] > 0.0) v += x_lgamma(gk + mk[k]) - l0;
    return v;
}

static double draw_gamma_weak(rng_t *r, double gamma, int64_t K, const double *mk, double a, double b)
{                                                                      /* slice sampling (Neal 2003) */
    double M = 0.0;
    for (int64_t k = 0; k < K; k++) M += mk[k];
    const double x0 = x_log(gamma), lev = lg_gamma_post(x0, K, mk, M, a, b) + x_log(runif(r));
    double lo = x0 - runif(r), hi = lo + 1.0;
    int j = (int)(32.0 * runif(r)), k = 31 - j;
    while (j > 0 && lg_gamma_post(lo, K, mk, M, a, b) > lev) { lo -= 1.0; j--; }
    while (k > 0 && lg_gamma_post(hi, K, mk, M, a, b) > lev) { hi += 1.0; k--; }
    for (;;) {
        const double x1 = lo + runif(r) * (hi - lo);
        if (lg_gamma_post(x1, K, mk, M, a, b) > lev) return x_exp(x1);
        if (x1 < x0) lo = x1; else hi = x1;
    }
}

static double draw_gamma_hdp(rng_t *r, double gamma, double kbar, double M, double a, double b)
{                                                                      /* exact HDP: Escobar & West (1995) */
    if (M <= 0.0) return x_exp(rlgamma(r, a)) / b;
    const double eta = rbeta(r, gamma + 1.0, M), rate = b - x_log(eta > TINY ? eta : TINY);
    const double odds = (a + kbar - 1.0) / (M * rate);
    const double shape = a + kbar - (runif(r) < odds / (1.0 + odds) ? 0.0 : 1.0);
    return x_exp(rlgamma(r, shape > 1e-3 ? shape : 1e-3)) / rate;
}

/* =================================================================================== emissions */
typedef struct { double *cnt, *sy, *syy, *lc, *lt, *lw, *lww; } stat_t;

static stat_t stat_new(int64_t K)
{
    stat_t s;
    s.cnt = calloc((size_t)(7 * K), sizeof(double));
    s.sy = s.cnt + K; s.syy = s.cnt + 2 * K; s.lc = s.cnt + 3 * K;
    s.lt = s.cnt + 4 * K; s.lw = s.cnt + 5 * K; s.lww = s.cnt + 6 * K;
    return s;
}

static void hard_stats(int64_t n, const double *y, const double *stt, const double *stw, const double *sww, int64_t C,
                       const int32_t *z, int64_t K, double temp, stat_t s)
{
    memset(s.cnt, 0, (size_t)(7 * K) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        const int64_t k = z[i];
        if (y[i] == y[i]) { s.cnt[k] += 1.0; s.sy[k] += y[i]; s.syy[k] += y[i] * y[i]; }
        if (C > 0 && sww[i] == sww[i]) {
            s.lc[k] += (double)C; s.lt[k] += stt[i]; s.lw[k] += stw[i]; s.lww[k] += sww[i];
        }
    }
    if (temp != 1.0) for (int64_t k = 0; k < 7 * K; k++) s.cnt[k] *= temp;
}

static void nig_post(double cnt, double sx, double sxx, double sxy_scale, double m0, double k0, double a0, double b0,
                     double *m, double *kn, double *an, double *bn)
{   /* y ~ N(mu, s2): sxy_scale = cnt;  w ~ N(a t, s2): cnt observations, sum t^2 = sxy_scale, sum t w = sx */
    *kn = k0 + sxy_scale;
    *m = (k0 * m0 + sx) / *kn;
    *an = a0 + 0.5 * cnt;
    const double q = k0 * m0 * m0 + sxx - *kn * *m * *m;
    *bn = b0 + 0.5 * (q > 0.0 ? q : 0.0);
}

static void draw_emissions(rng_t *r, const cfg_t *c, int64_t K, stat_t s, double *mu, double *sig2, double *ra,
                           double *rs2)
{
    double m, kn, an, bn;
    for (int64_t k = 0; k < K; k++) {
        nig_post(s.cnt[k], s.sy[k], s.syy[k], s.cnt[k], c->m0, c->k0, c->a0, c->b0, &m, &kn, &an, &bn);
        sig2[k] = bn / x_exp(rlgamma(r, an));
        mu[k] = m + sqrt(sig2[k] / kn) * rnorm(r);
    }
    if (c->leaf > 0)
        for (int64_t k = 0; k < K; k++) {
            nig_post(s.lc[k], s.lw[k], s.lww[k], s.lt[k], c->r0, c->l0, c->c0, c->d0, &m, &kn, &an, &bn);
            rs2[k] = bn / x_exp(rlgamma(r, an));
            ra[k] = m + sqrt(rs2[k] / kn) * rnorm(r);
        }
}

/* ===================================================================== comparison with the truth */
static double purity_error(int64_t n, const int32_t *zt, int64_t KT, const int32_t *z, int64_t K, int64_t *macro)
{   /* error after the best many-to-one map of sampled to true states; *macro: which true states share their
     * main sampled state, as a restricted growth string in decimal digits (0123 = all separate, 0000 = all merged) */
    int64_t cont[10][KMAX], dom[10], lab[10], good = 0, code = 0, used = 0;
    memset(cont, 0, sizeof cont);
    for (int64_t i = 0; i < n; i++) cont[zt[i]][z[i]]++;
    for (int64_t k = 0; k < K; k++) {
        int64_t mx = 0;
        for (int64_t a = 0; a < KT; a++) if (cont[a][k] > mx) mx = cont[a][k];
        good += mx;
    }
    for (int64_t a = 0; a < KT; a++) {
        dom[a] = 0;
        for (int64_t k = 1; k < K; k++) if (cont[a][k] > cont[a][dom[a]]) dom[a] = k;
        lab[a] = -1;
        for (int64_t b = 0; b < a; b++) if (dom[b] == dom[a]) lab[a] = lab[b];
        if (lab[a] < 0) lab[a] = used++;
        code = code * 10 + lab[a];
    }
    *macro = code;
    return 1.0 - (double)good / (double)n;
}

static void occupancy(int64_t n, const int32_t *z, int64_t K, int32_t *occ, int32_t *occ1)
{
    int64_t c[KMAX] = {0};
    for (int64_t i = 0; i < n; i++) c[z[i]]++;
    *occ = *occ1 = 0;
    for (int64_t k = 0; k < K; k++) { *occ += c[k] > 0; *occ1 += 100 * c[k] >= n; }
}

/* ======================================================================= weak-limit Gibbs sampler
 * Parameters in and out: z (n), hyper = (S, rho, gamma), beta, pi0, Pi, mu, sig2, ra, rs2.
 * One sweep (every step is an exact conditional, after partial collapsing in the valid order):
 *   1  z | Pi, theta                  blocked upward-downward draw, or one single-site scan
 *   2  tables m | z, S, rho, beta     override counts w_j | m_jj (sticky model)
 *   3  S | m;  rho | w, m;  gamma | m (beta and Pi integrated out)
 *   4  beta | m, gamma;  Pi | z, beta, S, rho
 *   5  (mu, sigma2) | z, y;  (ra, rs2) | z, w, t
 * Traces: ll (marginal log-likelihood at the start of the sweep), cll (log p(y | z, theta) of the new z),
 * occupied states, states with at least 1 % of the nodes, hyper-parameters, purity error, merge pattern. */
int64_t gibbs_run(const cfg_t *c, const int32_t *par, const double *y, const double *stt, const double *stw,
                  const double *sww, const double *temps, rng_t *r, int32_t *z, double *hyper, double *beta, double *pi0,
                  double *Pi, double *mu, double *sig2, double *ra, double *rs2, const int32_t *ztrue, double *t_ll,
                  double *t_cll, int32_t *t_occ, double *t_hyper, double *t_pur, int64_t *t_macro, uint8_t *keep_z,
                  double *keep_th)
{
    const int64_t n = c->n, K = c->K, KP = PAD(K), C = c->leaf;
    par_t *p = par_new(K);
    double *B = aligned_alloc(64, (size_t)(n * KP * 8 + 63) / 64 * 64);
    double n0[KMAX], a[KMAX], mk[KMAX], *nn = malloc((size_t)(K * K) * 8), *m = malloc((size_t)((K + 1) * K) * 8);
    stat_t st = stat_new(K);
    int32_t *cstart = NULL, *child = NULL;
    if (c->update == 1) {                                              /* children lists for the single-site scan */
        cstart = calloc((size_t)n + 2, sizeof(int32_t));
        child = malloc((size_t)n * sizeof(int32_t));
        for (int64_t i = 0; i < n; i++) if (par[i] >= 0) cstart[par[i] + 2]++;
        for (int64_t i = 0; i < n; i++) cstart[i + 2] += cstart[i + 1];
        for (int64_t i = 0; i < n; i++) if (par[i] >= 0) child[cstart[par[i] + 1]++] = (int32_t)i;
    }
    int64_t s = 0, kept = 0;
    for (; s < c->sweeps; s++) {
        const double temp = temps ? temps[s] : 1.0;
        /* 1 ------------------------------------------------------------------------------ states */
        par_set(p, pi0, Pi, mu, sig2, ra, rs2, C, temp);
        const double off = forest_emit(n, y, stt, stw, sww, C, p, B);
        if (c->update == 0) {
            t_ll[s] = off + forest_up(n, par, p, B, NULL, NULL, NULL);
            forest_draw(n, par, p, B, r, z);
        } else {
            t_ll[s] = NAN;
            for (int64_t i = 0; i < n; i++) {
                const double *row = par[i] < 0 ? p->pi0 : p->Pi + (int64_t)z[par[i]] * KP;
                double w[KMAX];
                for (int64_t k = 0; k < KP; k++) w[k] = row[k] * B[i * KP + k];
                for (int32_t q = cstart[i]; q < cstart[i + 1]; q++) {
                    const double *col = p->PiT + (int64_t)z[child[q]] * KP;
                    double mx = 0.0;
                    for (int64_t k = 0; k < KP; k++) { w[k] *= col[k]; if (w[k] > mx) mx = w[k]; }
                    if (mx > 0.0) for (int64_t k = 0; k < KP; k++) w[k] /= mx;
                }
                const int k = pick((int)KP, w, runif(r));
                z[i] = k < K ? k : (int32_t)K - 1;
            }
        }
        hard_stats(n, y, stt, stw, sww, C, z, K, 1.0, st);
        double cll = 0.0;                                              /* log p(y | z, theta) at temperature 1 */
        for (int64_t k = 0; k < K; k++) {
            cll += -0.5 * st.cnt[k] * (LOG2PI + x_log(sig2[k]))
                   - (st.syy[k] - 2.0 * mu[k] * st.sy[k] + mu[k] * mu[k] * st.cnt[k]) / (2.0 * sig2[k]);
            if (C > 0)
                cll += -0.5 * st.lc[k] * (LOG2PI + x_log(rs2[k]))
                       - (st.lww[k] - 2.0 * ra[k] * st.lw[k] + ra[k] * ra[k] * st.lt[k]) / (2.0 * rs2[k]);
        }
        t_cll[s] = cll;
        if (temp != 1.0) for (int64_t k = 0; k < 7 * K; k++) st.cnt[k] *= temp;
        count_transitions(n, par, z, K, n0, nn);
        if (c->trans_prior == 0) {
            /* 2 -------------------------------------------------------------------------- tables */
            const double S = hyper[0], rho = c->sticky ? hyper[1] : 0.0;
            draw_tables(r, K, n0, nn, S, rho, beta, m);
            double M = 0.0, Mt = 0.0, W = 0.0;
            for (int64_t k = 0; k < K; k++) mk[k] = 0.0;
            for (int64_t row = 0; row <= K; row++)
                for (int64_t k = 0; k < K; k++) {
                    M += m[row * K + k];
                    if (row > 0) Mt += m[row * K + k];
                    mk[k] += m[row * K + k];
                }
            if (c->sticky)
                for (int64_t j = 0; j < K; j++) {
                    const double q = rho / (rho + (1.0 - rho) * beta[j]);
                    for (int64_t i = 0; i < (int64_t)m[(j + 1) * K + j]; i++)
                        if (runif(r) < q) { mk[j] -= 1.0; W += 1.0; }
                }
            /* 3 ------------------------------------------------------------------ concentrations */
            if (!c->fix_hyper) {
                hyper[0] = draw_S(r, S, K, n0, nn, M, c->a_S, c->b_S);
                if (c->sticky) hyper[1] = rbeta(r, c->a_rho + W, c->b_rho + Mt - W);
                hyper[2] = draw_gamma_weak(r, hyper[2], K, mk, c->a_g, c->b_g);
            }
            /* 4 ---------------------------------------------------------------- weights and rows */
            for (int64_t k = 0; k < K; k++) a[k] = hyper[2] / (double)K + mk[k];
            rdirichlet(r, a, K, beta);
            for (int64_t k = 0; k < K; k++) a[k] = hyper[0] * beta[k] + n0[k];
            rdirichlet(r, a, K, pi0);
            const double rh = c->sticky ? hyper[1] : 0.0;
            for (int64_t j = 0; j < K; j++) {
                for (int64_t k = 0; k < K; k++)
                    a[k] = hyper[0] * ((1.0 - rh) * beta[k] + (j == k ? rh : 0.0)) + nn[j * K + k];
                rdirichlet(r, a, K, Pi + j * K);
            }
        } else {
            for (int64_t k = 0; k < K; k++) a[k] = c->c_dir + n0[k];
            rdirichlet(r, a, K, pi0);
            for (int64_t j = 0; j < K; j++) {
                for (int64_t k = 0; k < K; k++) a[k] = c->c_dir + nn[j * K + k];
                rdirichlet(r, a, K, Pi + j * K);
            }
        }
        /* 5 --------------------------------------------------------------------------- emissions */
        draw_emissions(r, c, K, st, mu, sig2, ra, rs2);
        /* ------------------------------------------------------------------------------- records */
        occupancy(n, z, K, t_occ + 2 * s, t_occ + 2 * s + 1);
        for (int q = 0; q < 3; q++) t_hyper[3 * s + q] = hyper[q];
        if (c->ktrue > 0) t_pur[s] = purity_error(n, ztrue, c->ktrue, z, K, t_macro + s);
        if (s >= c->burn && (s - c->burn) % c->thin == 0) {
            if (keep_z) for (int64_t i = 0; i < n; i++) keep_z[kept * n + i] = (uint8_t)z[i];
            if (keep_th) {
                double *q = keep_th + kept * (K + K * K + 4 * K);
                memcpy(q, pi0, (size_t)K * 8); q += K;
                memcpy(q, Pi, (size_t)(K * K) * 8); q += K * K;
                memcpy(q, mu, (size_t)K * 8); memcpy(q + K, sig2, (size_t)K * 8);
                for (int64_t k = 0; k < K; k++) { q[2 * K + k] = C > 0 ? ra[k] : 0.0; q[3 * K + k] = C > 0 ? rs2[k] : 1.0; }
            }
            kept++;
        }
        if (c->stop && c->ktrue > 0 && t_pur[s] < c->stop_err) { s++; break; }
    }
    par_free(p); free(B); free(nn); free(m); free(st.cnt); free(cstart); free(child);
    return s;
}

/* ============================================================ draws of an exact-HDP state for output
 * k explicit states plus one state that stands for the remaining mass beta_rest of the HDP.        */
static void keep_hdp_draw(rng_t *r, const cfg_t *c, int64_t k, const double *n0, const double *nn, int64_t KC,
                          const double *beta, double alpha, stat_t st, double *out)
{
    const int64_t Ko = c->kout;
    double a[KMAX + 1], w[KMAX + 1];
    memset(out, 0, (size_t)(Ko + Ko * Ko + 4 * Ko) * 8);
    double *pi0 = out, *Pi = out + Ko, *mu = Pi + Ko * Ko, *s2 = mu + Ko;
    for (int64_t q = 0; q < Ko; q++) { s2[q] = 1.0; out[Ko + Ko * Ko + 3 * Ko + q] = 1.0; }
    const int64_t e = k < Ko ? k : Ko - 1;                             /* explicit states that fit */
    for (int64_t row = -1; row <= e; row++) {
        double rest = alpha * beta[k];
        for (int64_t q = 0; q < k; q++) {
            const double v = alpha * beta[q] + (row < 0 ? n0[q] : (row < e ? nn[row * KC + q] : 0.0));
            if (q < e) a[q] = v; else rest += v;
        }
        a[e] = rest;
        rdirichlet(r, a, e + 1, w);
        memcpy(row < 0 ? pi0 : Pi + row * Ko, w, (size_t)(e + 1) * 8);
    }
    for (int64_t q = 0; q <= e; q++) {
        double m, kn, an, bn;
        nig_post(q < e ? st.cnt[q] : 0.0, q < e ? st.sy[q] : 0.0, q < e ? st.syy[q] : 0.0, q < e ? st.cnt[q] : 0.0,
                 c->m0, c->k0, c->a0, c->b0, &m, &kn, &an, &bn);
        s2[q] = bn / x_exp(rlgamma(r, an));
        mu[q] = m + sqrt(s2[q] / kn) * rnorm(r);
    }
}

/* ================================================== direct-assignment sampler, exact HDP, sequences
 * Transition rows and emissions are integrated out; the chain lives on (z, beta, alpha, gamma)
 * (Teh et al. 2006; Fox et al. 2011).  Sequences only: par[i] = i - 1 or -1.
 * beta holds the k occupied weights followed by the remaining mass; hyper = (alpha, 0, gamma).      */
int64_t da_run(const cfg_t *c, const int32_t *par, const double *y, rng_t *r, int32_t *z, double *hyper, double *beta,
               const int32_t *ztrue, double *t_cll, int32_t *t_occ, double *t_hyper, double *t_pur, int64_t *t_macro,
               uint8_t *keep_z, double *keep_th)
{
    const int64_t n = c->n, KC = c->K;
    double *nn = calloc((size_t)(KC * KC), 8), *nc = malloc((size_t)(KC * KC) * 8), *m = malloc((size_t)((KC + 1) * KC) * 8);
    double n0[KMAX], nr[KMAX] = {0.0}, lc[KMAX], q[KMAX], e[KMAX], mm[KMAX], lp[KMAX], w[KMAX], mk[KMAX + 1];
    double *lgr = malloc((size_t)(n + 2) * 8);                         /* log Gamma(a + 1/2) - log Gamma(a), a = a0 + j/2 */
    stat_t st = stat_new(KC);
    for (int64_t j = 0; j <= n; j++) lgr[j] = x_lgamma(c->a0 + 0.5 * j + 0.5) - x_lgamma(c->a0 + 0.5 * j);
    int64_t k = 0, s = 0, kept = 0;
    for (int64_t i = 0; i < n; i++) if (z[i] + 1 > k) k = z[i] + 1;
#define REFRESH(j) do {                                                                                 \
        double m_, kn_, an_, bn_;                                                                      \
        nig_post(st.cnt[j], st.sy[j], st.syy[j], st.cnt[j], c->m0, c->k0, c->a0, c->b0, &m_, &kn_, &an_, &bn_); \
        mm[j] = m_; e[j] = an_ + 0.5; q[j] = kn_ / (2.0 * bn_ * (kn_ + 1.0));                          \
        lc[j] = lgr[(int64_t)st.cnt[j]] + 0.5 * x_log(q[j] / 3.14159265358979323846);                  \
    } while (0)
    for (; s < c->sweeps; s++) {
        const double alpha = hyper[0], gamma = hyper[2];
        hard_stats(n, y, NULL, NULL, NULL, 0, z, KC, 1.0, st);
        count_transitions(n, par, z, KC, n0, nn);
        for (int64_t j = 0; j < k; j++) {
            nr[j] = 0.0;
            for (int64_t l = 0; l < k; l++) nr[j] += nn[j * KC + l];
            REFRESH(j);
        }
        double m_, kn_, an_, bn_;                                      /* prior predictive of a new state */
        nig_post(0, 0, 0, 0, c->m0, c->k0, c->a0, c->b0, &m_, &kn_, &an_, &bn_);
        const double q0 = kn_ / (2.0 * bn_ * (kn_ + 1.0)), lc0 = lgr[0] + 0.5 * x_log(q0 / 3.14159265358979323846);
        for (int64_t i = 0; i < n; i++) {
            const int64_t pa = par[i], ch = i + 1 < n && par[i + 1] == i ? i + 1 : -1;
            int64_t kc = z[i];
            if (pa < 0) n0[kc] -= 1.0; else { nn[z[pa] * KC + kc] -= 1.0; nr[z[pa]] -= 1.0; }
            if (ch >= 0) { nn[kc * KC + z[ch]] -= 1.0; nr[kc] -= 1.0; }
            st.cnt[kc] -= 1.0; st.sy[kc] -= y[i]; st.syy[kc] -= y[i] * y[i];
            z[i] = -1;
            if (st.cnt[kc] < 0.5) {                                    /* the state is empty: return its mass */
                beta[k] += beta[kc];
                const int64_t last = k - 1;
                if (kc != last) {                                      /* the last state takes its place */
                    for (int64_t j = 0; j < n; j++) if (z[j] == last) z[j] = (int32_t)kc;
                    beta[kc] = beta[last]; n0[kc] = n0[last]; nr[kc] = nr[last];
                    st.cnt[kc] = st.cnt[last]; st.sy[kc] = st.sy[last]; st.syy[kc] = st.syy[last];
                    for (int64_t j = 0; j < k; j++) nn[kc * KC + j] = nn[last * KC + j];
                    for (int64_t j = 0; j < k; j++) nn[j * KC + kc] = nn[j * KC + last];
                    REFRESH(kc);
                }
                for (int64_t j = 0; j < k; j++) nn[last * KC + j] = nn[j * KC + last] = 0.0;
                n0[last] = nr[last] = 0.0; st.cnt[last] = st.sy[last] = st.syy[last] = 0.0;
                beta[last] = beta[k];
                k--;
            } else REFRESH(kc);
            const int64_t zp = pa >= 0 ? z[pa] : -1, zc = ch >= 0 ? z[ch] : -1;
            for (int64_t j = 0; j < k; j++) { const double d = y[i] - mm[j]; lp[j] = lc[j] - e[j] * x_log(1.0 + q[j] * d * d); }
            { const double d = y[i] - c->m0; lp[k] = lc0 - (c->a0 + 0.5) * x_log(1.0 + q0 * d * d); }
            double mx = lp[0], tot = 0.0;
            for (int64_t j = 1; j <= k; j++) if (lp[j] > mx) mx = lp[j];
            for (int64_t j = 0; j < k; j++) {
                double f = alpha * beta[j] + (pa < 0 ? n0[j] : nn[zp * KC + j]);
                if (zc >= 0) {
                    const double same = zp == j ? 1.0 : 0.0;
                    f *= (alpha * beta[zc] + nn[j * KC + zc] + (zc == j ? same : 0.0)) / (alpha + nr[j] + same);
                }
                w[j] = f * x_exp(lp[j] - mx);
            }
            w[k] = k < KC - 1 ? alpha * beta[k] * (zc >= 0 ? beta[zc] : 1.0) * x_exp(lp[k] - mx) : 0.0;
            for (int64_t j = 0; j <= k; j++) tot += w[j];
            const double thr = runif(r) * tot;
            int64_t kn = 0;
            for (double cum = w[0]; cum < thr && kn < k; cum += w[++kn]) {}
            if (kn == k) {                                             /* open a new state */
                if (w[k] <= 0.0) kn = k - 1;
                else {
                    const double v = rbeta(r, 1.0, gamma), rest = beta[k];
                    beta[k] = v * rest;
                    beta[k + 1] = (1.0 - v) * rest > TINY ? (1.0 - v) * rest : TINY;
                    k++;
                }
            }
            z[i] = (int32_t)kn;
            if (pa < 0) n0[kn] += 1.0; else { nn[zp * KC + kn] += 1.0; nr[zp] += 1.0; }
            if (ch >= 0) { nn[kn * KC + zc] += 1.0; nr[kn] += 1.0; }
            st.cnt[kn] += 1.0; st.sy[kn] += y[i]; st.syy[kn] += y[i] * y[i];
            REFRESH(kn);
        }
        /* tables, alpha, gamma, beta (exact-HDP conditionals) */
        for (int64_t j = 0; j < k; j++) for (int64_t l = 0; l < k; l++) nc[j * k + l] = nn[j * KC + l];
        draw_tables(r, k, n0, nc, alpha, 0.0, beta, m);
        double M = 0.0;
        for (int64_t j = 0; j < k; j++) mk[j] = 0.0;
        for (int64_t row = 0; row <= k; row++) for (int64_t j = 0; j < k; j++) { mk[j] += m[row * k + j]; M += m[row * k + j]; }
        if (!c->fix_hyper) {
            hyper[0] = draw_S(r, alpha, k, n0, nc, M, c->a_S, c->b_S);
            hyper[2] = draw_gamma_hdp(r, gamma, (double)k, M, c->a_g, c->b_g);
        }
        mk[k] = hyper[2];
        rdirichlet(r, mk, k + 1, beta);
        /* records */
        double cll = 0.0;                                              /* log p(y | z), emissions integrated out */
        for (int64_t j = 0; j < k; j++) {
            nig_post(st.cnt[j], st.sy[j], st.syy[j], st.cnt[j], c->m0, c->k0, c->a0, c->b0, &m_, &kn_, &an_, &bn_);
            cll += -0.5 * st.cnt[j] * LOG2PI + 0.5 * x_log(c->k0 / kn_) + c->a0 * x_log(c->b0) - an_ * x_log(bn_)
                   + x_lgamma(an_) - x_lgamma(c->a0);
        }
        t_cll[s] = cll;
        occupancy(n, z, KC, t_occ + 2 * s, t_occ + 2 * s + 1);
        for (int j = 0; j < 3; j++) t_hyper[3 * s + j] = hyper[j];
        if (c->ktrue > 0) t_pur[s] = purity_error(n, ztrue, c->ktrue, z, KC, t_macro + s);
        if (s >= c->burn && (s - c->burn) % c->thin == 0) {
            if (keep_z) for (int64_t i = 0; i < n; i++) keep_z[kept * n + i] = (uint8_t)z[i];
            if (keep_th)
                keep_hdp_draw(r, c, k, n0, nn, KC, beta, hyper[0], st, keep_th + kept * (c->kout + c->kout * c->kout + 4 * c->kout));
            kept++;
        }
        if (c->stop && c->ktrue > 0 && t_pur[s] < c->stop_err) { s++; break; }
    }
#undef REFRESH
    free(nn); free(nc); free(m); free(lgr); free(st.cnt);
    return s;
}

/* ===================================================================== beam sampler, exact HDP
 * Slice variables u_i ~ U(0, Pi[z_par(i), z_i]) leave finitely many reachable states; the explicit states
 * are extended by stick breaking until no row keeps more than min u, and all states are then drawn in one
 * upward-downward pass over the transitions with Pi > u_i (Van Gael et al. 2008).
 * beta, pi0 and the rows of Pi hold the k explicit states followed by the remaining mass (stride K).  */
int64_t beam_run(const cfg_t *c, const int32_t *par, const double *y, rng_t *r, int32_t *z, double *hyper, double *beta,
                 double *pi0, double *Pi, double *mu, double *sig2, const int32_t *ztrue, double *t_cll, int32_t *t_occ,
                 double *t_hyper, double *t_pur, int64_t *t_macro, uint8_t *keep_z, double *keep_th)
{
    const int64_t n = c->n, KC = c->K;
    double *u = malloc((size_t)n * 8), *B = malloc((size_t)(n * KC) * 8), *PT = malloc((size_t)(KC * KC) * 8);
    double *nn = malloc((size_t)(KC * KC) * 8), *nc = malloc((size_t)(KC * KC) * 8), *m = malloc((size_t)((KC + 1) * KC) * 8);
    double n0[KMAX], a[KMAX + 1], mk[KMAX + 1], w[KMAX], lc[KMAX], lh[KMAX];
    int32_t map[KMAX];
    stat_t st = stat_new(KC);
    int64_t k = 0, s = 0, kept = 0;
    for (int64_t i = 0; i < n; i++) if (z[i] + 1 > k) k = z[i] + 1;
    for (; s < c->sweeps; s++) {
        const double alpha = hyper[0], gamma = hyper[2];
        double umin = 1e300;
        for (int64_t i = 0; i < n; i++) {
            const double pr = par[i] < 0 ? pi0[z[i]] : Pi[(int64_t)z[par[i]] * KC + z[i]];
            u[i] = runif(r) * pr;
            if (u[i] < umin) umin = u[i];
        }
        for (;;) {                                                     /* extend the explicit states */
            double mx = pi0[k];
            for (int64_t j = 0; j < k; j++) if (Pi[j * KC + k] > mx) mx = Pi[j * KC + k];
            if (mx <= umin || k >= KC - 1) break;
            const double v = rbeta(r, 1.0, gamma), rest = beta[k];
            beta[k] = v * rest > TINY ? v * rest : TINY;
            beta[k + 1] = (1.0 - v) * rest > TINY ? (1.0 - v) * rest : TINY;
            for (int64_t row = -1; row < k; row++) {
                double *x = row < 0 ? pi0 : Pi + row * KC;
                const double f = rbeta(r, alpha * beta[k], alpha * beta[k + 1]), t = x[k];
                x[k] = f * t; x[k + 1] = (1.0 - f) * t;
            }
            for (int64_t j = 0; j <= k + 1; j++) a[j] = alpha * beta[j];
            rdirichlet(r, a, k + 2, Pi + k * KC);
            sig2[k] = c->b0 / x_exp(rlgamma(r, c->a0));
            mu[k] = c->m0 + sqrt(sig2[k] / c->k0) * rnorm(r);
            k++;
        }
        for (int64_t j = 0; j < k; j++) {
            lc[j] = -0.5 * (LOG2PI + x_log(sig2[j])); lh[j] = 0.5 / sig2[j];
            for (int64_t l = 0; l < k; l++) PT[l * KC + j] = Pi[j * KC + l];
        }
        for (int64_t i = 0; i < n; i++) {
            double *b = B + i * KC, mx = -1e300;
            for (int64_t j = 0; j < k; j++) { const double d = y[i] - mu[j]; b[j] = lc[j] - lh[j] * d * d; if (b[j] > mx) mx = b[j]; }
            for (int64_t j = 0; j < k; j++) b[j] = x_exp(b[j] - mx);
        }
        for (int64_t i = n - 1; i >= 0; i--) {                         /* upward pass over the open transitions */
            double *b = B + i * KC, tot = 0.0;
            for (int64_t j = 0; j < k; j++) tot += b[j];
            for (int64_t j = 0; j < k; j++) b[j] /= tot;
            if (par[i] < 0) continue;
            for (int64_t j = 0; j < k; j++) w[j] = 0.0;
            for (int64_t l = 0; l < k; l++) {
                const double bl = b[l], ui = u[i], *col = PT + l * KC;
                for (int64_t j = 0; j < k; j++) w[j] += col[j] > ui ? bl : 0.0;
            }
            double *bp = B + (int64_t)par[i] * KC;
            for (int64_t j = 0; j < k; j++) bp[j] *= w[j] + TINY;
        }
        double cll = 0.0;
        for (int64_t i = 0; i < n; i++) {                              /* downward draw */
            const double *row = par[i] < 0 ? pi0 : Pi + (int64_t)z[par[i]] * KC, *b = B + i * KC;
            double tot = 0.0;
            for (int64_t j = 0; j < k; j++) { w[j] = row[j] > u[i] ? b[j] : 0.0; tot += w[j]; }
            const double thr = runif(r) * tot;
            int64_t q = 0;
            for (double cum = w[0]; cum < thr && q < k - 1; cum += w[++q]) {}
            z[i] = (int32_t)q;
            cll += lc[q] - lh[q] * (y[i] - mu[q]) * (y[i] - mu[q]);
        }
        t_cll[s] = cll;
        /* keep the occupied states, relabelled by first appearance */
        for (int64_t j = 0; j < k; j++) map[j] = -1;
        int64_t kn = 0;
        for (int64_t i = 0; i < n; i++) {
            if (map[z[i]] < 0) map[z[i]] = (int32_t)kn++;
            z[i] = map[z[i]];
        }
        for (int64_t j = 0; j < k; j++) if (map[j] >= 0) { a[map[j]] = beta[j]; }
        for (int64_t j = 0; j < kn; j++) beta[j] = a[j];
        k = kn;
        count_transitions(n, par, z, KC, n0, nn);
        hard_stats(n, y, NULL, NULL, NULL, 0, z, KC, 1.0, st);
        for (int64_t j = 0; j < k; j++) for (int64_t l = 0; l < k; l++) nc[j * k + l] = nn[j * KC + l];
        draw_tables(r, k, n0, nc, alpha, 0.0, beta, m);
        double M = 0.0;
        for (int64_t j = 0; j < k; j++) mk[j] = 0.0;
        for (int64_t row = 0; row <= k; row++) for (int64_t j = 0; j < k; j++) { mk[j] += m[row * k + j]; M += m[row * k + j]; }
        if (!c->fix_hyper) {
            hyper[0] = draw_S(r, alpha, k, n0, nc, M, c->a_S, c->b_S);
            hyper[2] = draw_gamma_hdp(r, gamma, (double)k, M, c->a_g, c->b_g);
        }
        mk[k] = hyper[2];
        rdirichlet(r, mk, k + 1, beta);
        for (int64_t row = -1; row < k; row++) {
            for (int64_t j = 0; j <= k; j++) a[j] = hyper[0] * beta[j] + (j < k ? (row < 0 ? n0[j] : nn[row * KC + j]) : 0.0);
            rdirichlet(r, a, k + 1, row < 0 ? pi0 : Pi + row * KC);
        }
        for (int64_t j = 0; j < k; j++) {
            double m_, kn_, an_, bn_;
            nig_post(st.cnt[j], st.sy[j], st.syy[j], st.cnt[j], c->m0, c->k0, c->a0, c->b0, &m_, &kn_, &an_, &bn_);
            sig2[j] = bn_ / x_exp(rlgamma(r, an_));
            mu[j] = m_ + sqrt(sig2[j] / kn_) * rnorm(r);
        }
        occupancy(n, z, KC, t_occ + 2 * s, t_occ + 2 * s + 1);
        for (int j = 0; j < 3; j++) t_hyper[3 * s + j] = hyper[j];
        if (c->ktrue > 0) t_pur[s] = purity_error(n, ztrue, c->ktrue, z, KC, t_macro + s);
        if (s >= c->burn && (s - c->burn) % c->thin == 0) {
            if (keep_z) for (int64_t i = 0; i < n; i++) keep_z[kept * n + i] = (uint8_t)z[i];
            if (keep_th)
                keep_hdp_draw(r, c, k, n0, nn, KC, beta, hyper[0], st, keep_th + kept * (c->kout + c->kout * c->kout + 4 * c->kout));
            kept++;
        }
        if (c->stop && c->ktrue > 0 && t_pur[s] < c->stop_err) { s++; break; }
    }
    free(u); free(B); free(PT); free(nn); free(nc); free(m); free(st.cnt);
    return s;
}

/* ===================================================================================== EM family
 * mode 0  EM (Baum-Welch): expected counts, then the mode of the parameters
 * mode 1  hard EM (Viterbi training): counts of the most probable configuration
 * mode 2  stochastic EM (Celeux & Diebolt 1985): counts of one posterior draw of the states
 * Objective: log p(y | theta) + sum_k log NIG(mu_k, sig2_k) [+ the same for the regression]; hard EM uses
 * the joint score of (y, z) instead of the marginal likelihood.  c->c_dir is the Dirichlet pseudo-count of
 * the transition rows (1 = maximum likelihood).  Stochastic EM returns its best iterate.
 * Returns the number of iterations; trace[t] is the objective at the start of iteration t.          */
static double log_nig(double m, double s2, double m0, double k0, double a0, double b0)
{
    return a0 * x_log(b0) - x_lgamma(a0) + 0.5 * x_log(k0 / (2.0 * 3.14159265358979323846)) - (a0 + 1.5) * x_log(s2)
           - (2.0 * b0 + k0 * (m - m0) * (m - m0)) / (2.0 * s2);
}

int64_t em_run(const cfg_t *c, const int32_t *par, const double *y, const double *stt, const double *stw,
               const double *sww, int64_t mode, int64_t max_iter, double tol, rng_t *r, double *pi0, double *Pi,
               double *mu, double *sig2, double *ra, double *rs2, int32_t *z, double *trace, double *loglik)
{
    const int64_t n = c->n, K = c->K, KP = PAD(K), C = c->leaf;
    par_t *p = par_new(K);
    const size_t sz = (size_t)(n * KP * 8 + 63) / 64 * 64;
    double *B = aligned_alloc(64, sz), *U = mode == 0 ? aligned_alloc(64, sz) : NULL, *G = mode == 0 ? aligned_alloc(64, sz) : NULL;
    double *X = aligned_alloc(64, (size_t)(KP * KP * 8 + 63) / 64 * 64), n0[KMAX], *nn = malloc((size_t)(K * K) * 8);
    double *best = malloc((size_t)(K * K + 5 * K) * 8), best_obj = -1e308;
    int32_t *zo = malloc((size_t)n * 4);
    stat_t st = stat_new(K);
    const int64_t Kleaf = C > 0 ? K : 0;
    int64_t it = 0;
    double obj = 0.0, prev = 0.0;
    for (;; it++) {
        par_set(p, pi0, Pi, mu, sig2, ra, rs2, C, 1.0);
        double ll;
        if (mode == 1) {
            memcpy(zo, z, (size_t)n * 4);
            ll = forest_viterbi(n, par, y, stt, stw, sww, C, p, z);
        } else {
            const double off = forest_emit(n, y, stt, stw, sww, C, p, B);
            ll = off + forest_up(n, par, p, B, U, NULL, NULL);
        }
        obj = ll;
        for (int64_t k = 0; k < K; k++) obj += log_nig(mu[k], sig2[k], c->m0, c->k0, c->a0, c->b0);
        for (int64_t k = 0; k < Kleaf; k++) obj += log_nig(ra[k], rs2[k], c->r0, c->l0, c->c0, c->d0);
        if (c->c_dir != 1.0)
            for (int64_t j = 0; j < K * K; j++) obj += (c->c_dir - 1.0) * x_log(Pi[j] + TINY);
        trace[it] = obj;
        *loglik = ll;
        if (mode == 2 && obj > best_obj) {                             /* stochastic EM keeps its best iterate */
            best_obj = obj;
            memcpy(best, pi0, (size_t)K * 8); memcpy(best + K, Pi, (size_t)(K * K) * 8);
            memcpy(best + K + K * K, mu, (size_t)K * 8); memcpy(best + 2 * K + K * K, sig2, (size_t)K * 8);
            if (C > 0) { memcpy(best + 3 * K + K * K, ra, (size_t)K * 8); memcpy(best + 4 * K + K * K, rs2, (size_t)K * 8); }
        }
        if (it >= max_iter) break;
        if (mode == 0 && it > 0 && fabs(obj - prev) <= tol * (1.0 + fabs(obj))) break;
        if (mode == 1 && it > 0 && memcmp(z, zo, (size_t)n * 4) == 0) break;
        prev = obj;
        /* counts */
        if (mode == 0) {
            forest_smooth(n, par, p, B, U, G, X);
            memset(st.cnt, 0, (size_t)(7 * K) * 8);
            memset(n0, 0, sizeof n0);
            for (int64_t i = 0; i < n; i++) {
                const double *g = G + i * KP;
                if (par[i] < 0) for (int64_t k = 0; k < K; k++) n0[k] += g[k];
                if (y[i] == y[i])
                    for (int64_t k = 0; k < K; k++) { st.cnt[k] += g[k]; st.sy[k] += g[k] * y[i]; st.syy[k] += g[k] * y[i] * y[i]; }
                if (C > 0 && sww[i] == sww[i])
                    for (int64_t k = 0; k < K; k++) {
                        st.lc[k] += g[k] * (double)C; st.lt[k] += g[k] * stt[i]; st.lw[k] += g[k] * stw[i]; st.lww[k] += g[k] * sww[i];
                    }
            }
            for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < K; k++) nn[j * K + k] = X[j * KP + k];
        } else {
            if (mode == 2) forest_draw(n, par, p, B, r, z);
            count_transitions(n, par, z, K, n0, nn);
            hard_stats(n, y, stt, stw, sww, C, z, K, 1.0, st);
        }
        /* maximisation */
        for (int64_t row = -1; row < K; row++) {
            const double *cnt = row < 0 ? n0 : nn + row * K;
            double *x = row < 0 ? pi0 : Pi + row * K, tot = 0.0;
            const double add = row < 0 ? 0.0 : c->c_dir - 1.0;
            for (int64_t k = 0; k < K; k++) tot += cnt[k] + add;
            for (int64_t k = 0; k < K; k++) x[k] = tot > 1e-200 ? (cnt[k] + add) / tot : 1.0 / (double)K;
        }
        for (int64_t k = 0; k < K; k++) {
            double m, kn, an, bn;
            if (mode == 0 || st.cnt[k] > 0.0 || mode == 2) {
                nig_post(st.cnt[k], st.sy[k], st.syy[k], st.cnt[k], c->m0, c->k0, c->a0, c->b0, &m, &kn, &an, &bn);
                mu[k] = m; sig2[k] = bn / (an + 1.5);
            }
            if (C > 0) {
                nig_post(st.lc[k], st.lw[k], st.lww[k], st.lt[k], c->r0, c->l0, c->c0, c->d0, &m, &kn, &an, &bn);
                ra[k] = m; rs2[k] = bn / (an + 1.5);
            }
        }
    }
    if (mode == 2) {
        memcpy(pi0, best, (size_t)K * 8); memcpy(Pi, best + K, (size_t)(K * K) * 8);
        memcpy(mu, best + K + K * K, (size_t)K * 8); memcpy(sig2, best + 2 * K + K * K, (size_t)K * 8);
        if (C > 0) { memcpy(ra, best + 3 * K + K * K, (size_t)K * 8); memcpy(rs2, best + 4 * K + K * K, (size_t)K * 8); }
    }
    par_free(p); free(B); free(U); free(G); free(X); free(nn); free(best); free(zo); free(st.cnt);
    return it;
}

/* ===================================================================== evaluation of given parameters
 * th: S draws of (pi0 [K], Pi [K x K], mu [K], sig2 [K], ra [K], rs2 [K]).                          */
void eval_loglik(int64_t n, const int32_t *par, const double *y, const double *stt, const double *stw, const double *sww,
                 int64_t C, int64_t K, int64_t S, const double *th, const int32_t *tree, int64_t ntree, double *out)
{   /* out[s, tree] = log p(observations of the tree | draw s) */
    par_t *p = par_new(K);
    const int64_t KP = PAD(K), stride = K * K + 5 * K;
    double *B = aligned_alloc(64, (size_t)(n * KP * 8 + 63) / 64 * 64);
    for (int64_t s = 0; s < S; s++) {
        const double *q = th + s * stride;
        double *o = out + s * ntree;
        par_set(p, q, q + K, q + K + K * K, q + 2 * K + K * K, q + 3 * K + K * K, q + 4 * K + K * K, C, 1.0);
        memset(o, 0, (size_t)ntree * 8);
        for (int64_t i = 0; i < n; i++) {                              /* the scales, tree by tree */
            double mx = -1e308;
            const int has_y = y[i] == y[i], has_leaf = C > 0 && sww[i] == sww[i];
            if (!has_y && !has_leaf) continue;
            for (int64_t k = 0; k < K; k++) {
                double l = 0.0;
                if (has_y) l += p->c[k] - p->h[k] * (y[i] - p->mu[k]) * (y[i] - p->mu[k]);
                if (has_leaf) l += p->cl[k] - p->hl[k] * (sww[i] - 2.0 * p->ra[k] * stw[i] + p->ra[k] * p->ra[k] * stt[i]);
                if (l > mx) mx = l;
            }
            o[tree[i]] += mx;
        }
        forest_emit(n, y, stt, stw, sww, C, p, B);
        forest_up(n, par, p, B, NULL, tree, o);
    }
    par_free(p); free(B);
}

void eval_smooth(int64_t n, const int32_t *par, const double *y, const double *stt, const double *stw, const double *sww,
                 int64_t C, int64_t K, int64_t S, const double *th, double *G_out, double *gain_out, double *X_out,
                 double *ll_out)
{   /* averaged over the draws: G_out (n x K) marginals, gain_out (n) = E[ra(z_i)], X_out (K x K) counts */
    par_t *p = par_new(K);
    const int64_t KP = PAD(K), stride = K * K + 5 * K;
    const size_t sz = (size_t)(n * KP * 8 + 63) / 64 * 64;
    double *B = aligned_alloc(64, sz), *U = aligned_alloc(64, sz), *G = aligned_alloc(64, sz);
    double *X = aligned_alloc(64, (size_t)(KP * KP * 8 + 63) / 64 * 64);
    if (G_out) memset(G_out, 0, (size_t)(n * K) * 8);
    if (gain_out) memset(gain_out, 0, (size_t)n * 8);
    if (X_out) memset(X_out, 0, (size_t)(K * K) * 8);
    for (int64_t s = 0; s < S; s++) {
        const double *q = th + s * stride, *ra = q + 3 * K + K * K;
        par_set(p, q, q + K, q + K + K * K, q + 2 * K + K * K, ra, q + 4 * K + K * K, C, 1.0);
        const double off = forest_emit(n, y, stt, stw, sww, C, p, B);
        const double ll = off + forest_up(n, par, p, B, U, NULL, NULL);
        if (ll_out) ll_out[s] = ll;
        forest_smooth(n, par, p, B, U, G, X);
        for (int64_t i = 0; i < n; i++) {
            double g = 0.0;
            for (int64_t k = 0; k < K; k++) { if (G_out) G_out[i * K + k] += G[i * KP + k] / (double)S; g += G[i * KP + k] * ra[k]; }
            if (gain_out) gain_out[i] += g / (double)S;
        }
        if (X_out) for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < K; k++) X_out[j * K + k] += X[j * KP + k] / (double)S;
    }
    par_free(p); free(B); free(U); free(G); free(X);
}

double eval_viterbi(int64_t n, const int32_t *par, const double *y, const double *stt, const double *stw,
                    const double *sww, int64_t C, int64_t K, const double *th, int32_t *z)
{
    par_t *p = par_new(K);
    par_set(p, th, th + K, th + K + K * K, th + 2 * K + K * K, th + 3 * K + K * K, th + 4 * K + K * K, C, 1.0);
    const double s = forest_viterbi(n, par, y, stt, stw, sww, C, p, z);
    par_free(p);
    return s;
}

void sim_states(int64_t n, const int32_t *par, int64_t K, const double *pi0, const double *Pi, rng_t *r, int32_t *z)
{   /* one realisation of the hidden process */
    for (int64_t i = 0; i < n; i++) {
        const double *row = par[i] < 0 ? pi0 : Pi + (int64_t)z[par[i]] * K;
        const double u = runif(r);
        double cum = row[0];
        int64_t k = 0;
        while (cum < u && k < K - 1) cum += row[++k];
        z[i] = (int32_t)k;
    }
}

int64_t kernel_abi(void) { return (int64_t)sizeof(cfg_t) * 1000 + (int64_t)sizeof(rng_t); }
