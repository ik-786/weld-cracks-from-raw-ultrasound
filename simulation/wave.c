/* Elastic waves in a plane section: velocity-stress finite differences on a staggered grid,
 * fourth order in space (second order next to voids), second order in time.
 *
 * Column i, row k:  sxx, szz at (i, k)      vx at (i+1/2, k)
 *                   sxz at (i+1/2, k+1/2)   vz at (i, k+1/2)
 * Arrays are [column][row], rows contiguous. All coefficients include dt/h. Voids have zero
 * coefficients, which makes their surfaces free of traction. Where the surface of the plates is
 * flat, the one-sided differences of Kristek, Moczo and Archuleta (2002) are used instead
 * ("W-AFDA"), which carry surface waves far more accurately. Several time steps are done in
 * one sweep over the columns, each four columns behind the one before, so that the work stays
 * in the cache.
 */
#if defined(__SSE__)
#include <immintrin.h>
#endif

#define C1 1.125f
#define C2 (-1.0f / 24.0f)

typedef struct {
    int nx, nz;                          /* columns, rows (stride) */
    const float *bx, *bz, *l2m, *lam, *mu;
    const float *damp;                   /* factor per column and half step */
    const int *vfirst, *vnode, *sfirst, *snode;  /* nodes next to voids, per column */
    const int *above, *below;            /* first and last solid row where the surfaces are flat, or -1 */
} Model;

static void velocity(const Model *m, float *restrict vx, float *restrict vz, const float *restrict sxx,
                     const float *restrict szz, const float *restrict sxz, int i, float *keep)
{
    const int n = m->nz;
    const long o = (long)i * n;
    float *restrict x = vx + o, *restrict z = vz + o;
    const float *bx = m->bx + o, *bz = m->bz + o;
    const float *a0 = sxx + o - n, *a1 = sxx + o, *a2 = sxx + o + n, *a3 = sxx + o + 2 * n;
    const float *c0 = sxz + o - 2 * n, *c1 = sxz + o - n, *c2 = sxz + o, *c3 = sxz + o + n;
    const float *d = szz + o;
    const int f = m->vfirst[i], l = m->vfirst[i + 1];
    for (int q = f; q < l; q++) {
        keep[2 * (q - f)] = x[m->vnode[q]];
        keep[2 * (q - f) + 1] = z[m->vnode[q]];
    }
    float xkeep[2][3] = {{0}};
    for (int side = 0; side < 2; side++) {
        const int e = side ? m->below[i] : m->above[i];
        if (e < 0) continue;
        xkeep[side][0] = x[e];
        xkeep[side][1] = z[side ? e : e - 1];
        xkeep[side][2] = z[side ? e - 1 : e];
    }
#pragma GCC ivdep
    for (int k = 2; k < n - 2; k++) {
        x[k] += bx[k] * (C1 * (a2[k] - a1[k] + c2[k] - c2[k - 1]) + C2 * (a3[k] - a0[k] + c2[k + 1] - c2[k - 2]));
        z[k] += bz[k] * (C1 * (c2[k] - c1[k] + d[k + 1] - d[k]) + C2 * (c3[k] - c0[k] + d[k + 2] - d[k - 1]));
    }
    for (int q = f; q < l; q++) {
        const int k = m->vnode[q];
        x[k] = keep[2 * (q - f)] + bx[k] * (a2[k] - a1[k] + c2[k] - c2[k - 1]);
        z[k] = keep[2 * (q - f) + 1] + bz[k] * (c2[k] - c1[k] + d[k + 1] - d[k]);
    }
    for (int side = 0; side < 2; side++) {
        const int e = side ? m->below[i] : m->above[i]; /* outermost solid row, then inwards with s */
        if (e < 0) continue;
        const int s = side ? -1 : 1, w = side ? 0 : -1;  /* vz and sxz of the surface are in row e + w */
        const float sg = (float)s;
#define XZ(q) c2[e + w + (q) * s]
#define ZZ(q) d[e + (q) * s]
        x[e] = xkeep[side][0] + bx[e] * (C1 * (a2[e] - a1[e]) + C2 * (a3[e] - a0[e]) +
               sg * (17.0f / 24 * XZ(1) + 3.0f / 8 * XZ(2) - 5.0f / 24 * XZ(3) + 1.0f / 24 * XZ(4)));
        z[e + w] = xkeep[side][1] + 0.5f * bz[e + w] * sg *
                   (35.0f / 8 * ZZ(0) - 35.0f / 24 * ZZ(1) + 21.0f / 40 * ZZ(2) - 5.0f / 56 * ZZ(3));
        const int k = e + w + s;
        z[k] = xkeep[side][2] + bz[k] * (C1 * (c2[k] - c1[k]) + C2 * (c3[k] - c0[k]) +
               sg * (-31.0f / 24 * ZZ(0) + 29.0f / 24 * ZZ(1) - 3.0f / 40 * ZZ(2) + 1.0f / 168 * ZZ(3)));
#undef XZ
#undef ZZ
    }
    const float g = m->damp[i];
    if (g != 1.0f)
        for (int k = 0; k < n; k++) { x[k] *= g; z[k] *= g; }
}

static void stress(const Model *m, const float *restrict vx, const float *restrict vz, float *restrict sxx,
                   float *restrict szz, float *restrict sxz, int i, float *keep)
{
    const int n = m->nz;
    const long o = (long)i * n;
    float *restrict a = sxx + o, *restrict d = szz + o, *restrict c = sxz + o;
    const float *l2m = m->l2m + o, *lam = m->lam + o, *mu = m->mu + o;
    const float *x0 = vx + o - 2 * n, *x1 = vx + o - n, *x2 = vx + o, *x3 = vx + o + n;
    const float *z0 = vz + o - n, *z1 = vz + o, *z2 = vz + o + n, *z3 = vz + o + 2 * n;
    const int f = m->sfirst[i], l = m->sfirst[i + 1];
    for (int q = f; q < l; q++) {
        const int k = m->snode[q];
        keep[3 * (q - f)] = a[k];
        keep[3 * (q - f) + 1] = d[k];
        keep[3 * (q - f) + 2] = c[k];
    }
    float skeep[2][3] = {{0}};
    for (int side = 0; side < 2; side++) {
        const int e = side ? m->below[i] : m->above[i];
        if (e < 0) continue;
        skeep[side][0] = a[e];
        skeep[side][1] = d[e];
        skeep[side][2] = c[side ? e - 1 : e];
    }
#pragma GCC ivdep
    for (int k = 2; k < n - 2; k++) {
        const float ex = C1 * (x2[k] - x1[k]) + C2 * (x3[k] - x0[k]);
        const float ez = C1 * (z1[k] - z1[k - 1]) + C2 * (z1[k + 1] - z1[k - 2]);
        a[k] += l2m[k] * ex + lam[k] * ez;
        d[k] += lam[k] * ex + l2m[k] * ez;
        c[k] += mu[k] * (C1 * (x2[k + 1] - x2[k] + z2[k] - z1[k]) + C2 * (x2[k + 2] - x2[k - 1] + z3[k] - z0[k]));
    }
    for (int q = f; q < l; q++) {
        const int k = m->snode[q];
        const float ex = x2[k] - x1[k], ez = z1[k] - z1[k - 1];
        a[k] = keep[3 * (q - f)] + l2m[k] * ex + lam[k] * ez;
        d[k] = keep[3 * (q - f) + 1] + lam[k] * ex + l2m[k] * ez;
        c[k] = keep[3 * (q - f) + 2] + mu[k] * (x2[k + 1] - x2[k] + z2[k] - z1[k]);
    }
    for (int side = 0; side < 2; side++) {
        const int e = side ? m->below[i] : m->above[i];
        if (e < 0) continue;
        const int s = side ? -1 : 1, w = side ? 0 : -1, k = e + w + s;
        const float sg = (float)s;
#define VZ(q) z1[e + w + (q) * s]
#define VX(q) x2[e + (q) * s]
        const float ex = C1 * (x2[e] - x1[e]) + C2 * (x3[e] - x0[e]);
        const float ez = sg * (-11.0f / 12 * VZ(0) + 17.0f / 24 * VZ(1) + 3.0f / 8 * VZ(2) - 5.0f / 24 * VZ(3) + 1.0f / 24 * VZ(4));
        a[e] = skeep[side][0] + l2m[e] * ex + lam[e] * ez;
        d[e] = skeep[side][1] + lam[e] * ex + l2m[e] * ez;
        c[k] = skeep[side][2] + mu[k] * (C1 * (z2[k] - z1[k]) + C2 * (z3[k] - z0[k]) +
               1.0f / 22 * (C1 * (z2[e + w] - z1[e + w]) + C2 * (z3[e + w] - z0[e + w])) +
               sg * (-577.0f / 528 * VX(0) + 201.0f / 176 * VX(1) - 9.0f / 176 * VX(2) + 1.0f / 528 * VX(3)));
#undef VZ
#undef VX
    }
    const float g = m->damp[i];
    if (g != 1.0f)
        for (int k = 0; k < n; k++) { a[k] *= g; d[k] *= g; c[k] *= g; }
}

/* One transmission. Sources and receivers are given per column: srow[i] >= 0 is the row of the
 * loaded surface node (vz) with weight sw[i] (times the pulse); rrow[i] >= 0 is the row of a
 * receiving node, which counts for channel rch[i] with weight rw[i]. Every `every` steps the
 * channels are written to out[sample][channel]. Fields must be zero on entry. */
int wave_run(int nx, int nz, int nt, int block, const float *bx, const float *bz, const float *l2m, const float *lam,
             const float *mu, const float *damp, const int *vfirst, const int *vnode, const int *sfirst,
             const int *snode, const int *above, const int *below, float *vx, float *vz, float *sxx, float *szz, float *sxz, const float *pulse,
             const int *srow, const float *sw, const int *rrow, const int *rch, const float *rw, int nch, int every,
             float *out, float *keep, int start)
{
    const Model m = {nx, nz, bx, bz, l2m, lam, mu, damp, vfirst, vnode, sfirst, snode, above, below};
#if defined(__SSE__)
    _mm_setcsr(_mm_getcsr() | 0x8040); /* no denormal numbers ahead of the waves */
#endif
    for (int t0 = start; t0 < start + nt; t0 += block) {
        const int steps = t0 + block <= start + nt ? block : start + nt - t0;
        for (int p = 2; p < nx - 2 + 4 * steps; p++)
            for (int s = 0; s < steps; s++) {
                const int i = p - 4 * s, t = t0 + s;
                if (i >= 2 && i < nx - 2) {
                    velocity(&m, vx, vz, sxx, szz, sxz, i, keep);
                    if (srow[i] >= 0) { /* the traction is the value of szz on the surface */
                        const long o = (long)i * nz + srow[i];
                        const float p = sw[i] * pulse[t];
                        vz[o] += p * bz[o] * (above[i] >= 0 ? 352.0f / 210 : 1.0f);
                        if (above[i] >= 0) vz[o + 1] -= p * bz[o + 1] * 16.0f / 105;
                    }
                    if (rrow[i] >= 0 && t % every == 0)
                        out[(long)(t / every) * nch + rch[i]] += rw[i] * vz[(long)i * nz + rrow[i]];
                }
                if (i - 2 >= 2 && i - 2 < nx - 2)
                    stress(&m, vx, vz, sxx, szz, sxz, i - 2, keep);
            }
    }
    return 0;
}
