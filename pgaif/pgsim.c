/* Closed-loop quadrotor simulator of the PG-AIF benchmark.
 * Outer position loop at the frame rate, inner attitude loop and rigid-body integration at nsub substeps per frame.
 * Interventions are driven per frame by a bit mask: 1 wind, 2 obstacle, 4 sensor, 8 GNSS drift, 16 actuator, 32 payload.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

typedef struct { uint64_t s[2]; int has; double spare; } rng_t;
static uint64_t splitmix(uint64_t *x) { uint64_t z = (*x += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static inline uint64_t xs(rng_t *r) { uint64_t s1 = r->s[0]; const uint64_t s0 = r->s[1]; r->s[0] = s0; s1 ^= s1 << 23; r->s[1] = s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26); return r->s[1] + s0; }
static inline double ur(rng_t *r) { return (double)(xs(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline double nr(rng_t *r) {
    if (r->has) { r->has = 0; return r->spare; }
    double u, v, s;
    do { u = 2 * ur(r) - 1; v = 2 * ur(r) - 1; s = u * u + v * v; } while (s >= 1 || s == 0);
    s = sqrt(-2 * log(s) / s); r->spare = v * s; r->has = 1; return u * s;
}
static inline double clipd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

/* P: physical and controller constants
 * 0 M0, 1-3 J0, 4-6 Kp, 7-9 Kd, 10-12 Kpe, 13-15 Kde, 16 axy_max, 17 az_max, 18 tau_max, 19 ang_max, 20 g0,
 * 21 sigma_proc_acc, 22 sigma_proc_rate
 * E: episode constants: 0-11 x0 (p, v, eta, omega), 12 cd, 13 sG0, 14 sI0, 15 sw0, 16 sbaro
 * per frame: flags[K], alpha[K], pobs[3K], dw[3K], dG[3K], ds[3K], jstar[K], dcom[2K], pref/vref/aref[3K]
 * out[K*NOUT]
 */
#define NOUT 32
int simulate(int K, int nsub, double dt, const double *P, const double *E, uint64_t seed,
             const int *flags, const double *alpha, const double *pobs, const double *dw, const double *dG,
             const double *ds, const int *jstar, const double *dcom,
             const double *pref, const double *vref, const double *aref, double *out)
{
    rng_t r; uint64_t sx = seed; r.s[0] = splitmix(&sx); r.s[1] = splitmix(&sx); r.has = 0;
    const double M0 = P[0], g0 = P[20], h = dt / nsub;
    double p[3], v[3], eta[3], om[3];
    for (int i = 0; i < 3; i++) { p[i] = E[i]; v[i] = E[3 + i]; eta[i] = E[6 + i]; om[i] = E[9 + i]; }
    const double cd = E[12], sG0 = E[13], sI0 = E[14], sw0 = E[15], sbaro = E[16];
    double w[3] = {0, 0, 0}, bs[3] = {0, 0, 0}, bimu[3] = {0, 0, 0}, bG[3] = {0, 0, 0};
    double accm[3] = {0, 0, -0.0};
    for (int i = 0; i < 3; i++) accm[i] = 0;
    for (int k = 0; k < K; k++) {
        const double t = k * dt, a = alpha[k];
        const int f = flags[k];
        const int gw = (f & 1) != 0, go = (f & 2) != 0, gs = (f & 4) != 0, gd = (f & 8) != 0, ga = (f & 16) != 0, gp = (f & 32) != 0;
        /* intervention states */
        double F[3];
        for (int i = 0; i < 3; i++) w[i] = 0.93 * w[i] + 0.45 * nr(&r);
        for (int i = 0; i < 3; i++)
            F[i] = gw * (2 + 7 * a) * (0.72 * dw[3 * k + i] + 0.28 * w[i] / 3) + gw * (1.5 + 2.5 * a) * sin(1.2 * t) * dw[3 * k + i];
        for (int i = 0; i < 3; i++) {
            bs[i] = 0.985 * bs[i] + gs * (0.010 + 0.025 * a) * ds[3 * k + i] + 0.001 * nr(&r);
            bimu[i] = 0.992 * bimu[i] + gs * (0.004 + 0.012 * a) * ds[3 * k + i] + 0.0005 * nr(&r);
            if (gd) bG[i] += (0.010 + 0.028 * a) * dG[3 * k + i]; else bG[i] *= 0.997;
        }
        const double sG = sG0 * (1 + 5 * a * gs), sI = sI0 * (1 + 4.5 * a * gs), sw = sw0 * (1 + 4 * a * gs);
        const double bbaro = 0.12 * a * gs * sin(0.7 * t);
        const double fT = 1 - ga * (0.10 + 0.28 * a);
        double ftau[3];
        for (int i = 0; i < 3; i++) ftau[i] = 1 - ga * (i == jstar[k]) * (0.22 + 0.38 * a);
        const double M = M0 * (1 + gp * (0.12 + 0.28 * a));
        double J[3], tcom[3];
        for (int i = 0; i < 3; i++) J[i] = P[1 + i] * (1 + gp * (0.10 + 0.22 * a));
        tcom[0] = gp * (0.05 + 0.18 * a) * dcom[2 * k]; tcom[1] = gp * (0.05 + 0.18 * a) * dcom[2 * k + 1]; tcom[2] = 0;
        /* measurements */
        double pG[3], vG[3], aI[3], wg[3];
        const double sv = 0.025 + 0.7 * sG;
        for (int i = 0; i < 3; i++) {
            pG[i] = p[i] + bG[i] + bs[i] + sG * nr(&r);
            vG[i] = v[i] + 0.20 * bs[i] + sv * nr(&r);
            aI[i] = accm[i] + bimu[i] + sI * nr(&r);
            wg[i] = om[i] + sw * nr(&r);
        }
        const double hb = p[2] + bbaro + sbaro * nr(&r);
        /* outer loop */
        double ac[3], aobs[3] = {0, 0, 0};
        if (go) {
            double dx[3], dd = 0;
            for (int i = 0; i < 3; i++) { dx[i] = p[i] - pobs[3 * k + i]; dd += dx[i] * dx[i]; }
            dd = sqrt(dd);
            const double gain = 4 * clipd((3.2 - dd) / 3.2, 0, 1) / (dd + 1e-6);
            for (int i = 0; i < 3; i++) aobs[i] = gain * dx[i];
        }
        for (int i = 0; i < 3; i++)
            ac[i] = aref[3 * k + i] + P[4 + i] * (pref[3 * k + i] - pG[i]) + P[7 + i] * (vref[3 * k + i] - vG[i]) + aobs[i];
        double sat_h = 0, sat_v = 0;
        const double nh = sqrt(ac[0] * ac[0] + ac[1] * ac[1]);
        if (nh > P[16]) { ac[0] *= P[16] / nh; ac[1] *= P[16] / nh; sat_h = 1; }
        if (fabs(ac[2]) > P[17]) { ac[2] = clipd(ac[2], -P[17], P[17]); sat_v = 1; }
        const double psic = 0.0;
        double etac[3];
        etac[1] = clipd((cos(psic) * ac[0] + sin(psic) * ac[1]) / g0, -P[19], P[19]);
        etac[0] = clipd((sin(psic) * ac[0] - cos(psic) * ac[1]) / g0, -P[19], P[19]);
        etac[2] = psic;
        /* inner loop */
        double Tm = 0, taum[3] = {0, 0, 0}, satt = 0, am[3] = {0, 0, 0};
        for (int j = 0; j < nsub; j++) {
            double tau[3]; int st = 0;
            for (int i = 0; i < 3; i++) {
                tau[i] = P[10 + i] * (etac[i] - eta[i]) - P[13 + i] * om[i];
                if (fabs(tau[i]) > P[18]) { tau[i] = clipd(tau[i], -P[18], P[18]); st = 1; }
            }
            const double cph = cos(eta[0]), sph = sin(eta[0]), cth = cos(eta[1]), sth = sin(eta[1]), cps = cos(eta[2]), sps = sin(eta[2]);
            const double T = clipd(M0 * (g0 + ac[2]) / (cph * cth + 1e-3), 0.15 * M0 * g0, 2.2 * M0 * g0);
            const double Ta = fT * T;
            double b3[3] = {cph * sth * cps + sph * sps, cph * sth * sps - sph * cps, cph * cth};
            double acc[3], wd[3], ed[3];
            for (int i = 0; i < 3; i++) acc[i] = b3[i] * Ta / M + F[i] / M - cd * v[i] + P[21] * nr(&r);
            acc[2] -= g0;
            double Jw[3] = {J[0] * om[0], J[1] * om[1], J[2] * om[2]};
            double cr[3] = {om[1] * Jw[2] - om[2] * Jw[1], om[2] * Jw[0] - om[0] * Jw[2], om[0] * Jw[1] - om[1] * Jw[0]};
            for (int i = 0; i < 3; i++) wd[i] = (ftau[i] * tau[i] + tcom[i] - cr[i]) / J[i] + P[22] * nr(&r);
            const double tth = sth / cth;
            ed[0] = om[0] + sph * tth * om[1] + cph * tth * om[2];
            ed[1] = cph * om[1] - sph * om[2];
            ed[2] = (sph * om[1] + cph * om[2]) / cth;
            for (int i = 0; i < 3; i++) { p[i] += h * v[i]; v[i] += h * acc[i]; eta[i] += h * ed[i]; om[i] += h * wd[i]; }
            Tm += T; satt += st;
            for (int i = 0; i < 3; i++) { taum[i] += tau[i]; am[i] += acc[i]; }
        }
        for (int i = 0; i < 3; i++) { accm[i] = am[i] / nsub; taum[i] /= nsub; }
        Tm /= nsub; satt /= nsub;
        double *o = out + (size_t)k * NOUT;
        for (int i = 0; i < 3; i++) { o[i] = pG[i]; o[3 + i] = vG[i]; o[6 + i] = aI[i]; o[9 + i] = wg[i]; }
        o[12] = hb;
        for (int i = 0; i < 3; i++) o[13 + i] = ac[i];
        o[16] = Tm;
        for (int i = 0; i < 3; i++) o[17 + i] = taum[i];
        o[20] = sat_h; o[21] = sat_v; o[22] = satt;
        for (int i = 0; i < 3; i++) { o[23 + i] = p[i]; o[26 + i] = v[i]; o[29 + i] = eta[i]; }
        if (!isfinite(p[0]) || !isfinite(v[0]) || !isfinite(eta[0])) return k + 1;
    }
    return 0;
}
