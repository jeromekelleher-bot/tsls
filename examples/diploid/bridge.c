/* Smooth untyped sites between markers. Rows of a,b are independent
 * probability vectors on the left and right, packed as u followed by v.
 * Compute the two possible alignments, keeping only one global labelling. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

void
bridge(int n, int l, int r, const double *a, const double *b, const double *wa,
    const double *wb, double left, double right, int m, const double *x,
    const int64_t *offset, const int32_t *ids, const int8_t *flip, double *out)
{
    const double d = exp(left - right);
    const double reset = (1 - d) / n;
    double total = 0;
    for (int i = 0; i < l; i++) {
        const double *u = a + 2 * i * n, *v = u + n;
        for (int j = 0; j < 2 * r; j++) {
            const double *p = b + j * n, *q = b + (j ^ 1) * n;
            double up = 0, vq = 0;
            for (int k = 0; k < n; k++) {
                up += u[k] * p[k];
                vq += v[k] * q[k];
            }
            up = d * up + reset;
            vq = d * vq + reset;
            const double w = wa[i] * wb[j / 2];
            total += w * up * vq;
            for (int t = 0; t < m; t++) {
                double s = exp(left - x[t]), h = exp(x[t] - right);
                double y = 0, z = 0;
                for (int64_t k = offset[t]; k < offset[t + 1]; k++) {
                    int c = ids[k];
                    y += (s * u[c] + (1 - s) / n) * (h * p[c] + (1 - h) / n);
                    z += (s * v[c] + (1 - s) / n) * (h * q[c] + (1 - h) / n);
                }
                if (flip[t]) {
                    y = up - y;
                    z = vq - z;
                }
                out[3 * t] += w * (up - y) * (vq - z);
                out[3 * t + 1] += w * (y * (vq - z) + z * (up - y));
                out[3 * t + 2] += w * y * z;
            }
        }
    }
    for (int t = 0; t < 3 * m; t++)
        out[t] /= total;
}

/* Direct dense oracle. Each kernel argument is symmetric and sums to 1. */
void
dense(int n, const double *a, const double *b, double left, double right, int m,
    const double *x, const int8_t *panel, double *out)
{
    double u[n], v[n];
    for (int i = 0; i < n; i++) {
        u[i] = v[i] = 0;
        for (int j = 0; j < n; j++) {
            u[i] += a[i * n + j] / n;
            v[i] += b[i * n + j] / n;
        }
    }
    for (int t = 0; t < m; t++) {
        double s = exp(left - x[t]), h = exp(x[t] - right);
        double y = 0, z = 0, total = 0;
        for (int i = 0; i < n; i++) {
            double row = 0, alt = 0;
            for (int j = 0; j < n; j++) {
                double f = s * s * a[i * n + j] + s * (1 - s) * (u[i] + u[j])
                           + pow((1 - s) / n, 2);
                double g = h * h * b[i * n + j] + h * (1 - h) * (v[i] + v[j])
                           + pow((1 - h) / n, 2);
                row += f * g;
                alt += f * g * panel[t * n + j];
            }
            total += row;
            y += panel[t * n + i] * row;
            z += panel[t * n + i] * alt;
        }
        out[3 * t] = 1 - (2 * y - z) / total;
        out[3 * t + 1] = 2 * (y - z) / total;
        out[3 * t + 2] = z / total;
    }
}
