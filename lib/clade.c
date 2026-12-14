/* Exact smoothing under the two Poisson clocks in docs/likelihood_model.md. */
#include "tsls.h"
#include <math.h>
#include <string.h>

/* For biallelic sites store the less frequent allele as a list of sample
 * indices or a bitmap, whichever is smaller. Other sites use a byte per donor. */
typedef struct {
    double position;
    size_t num_alleles, count;
    tsls_allele_t minor;
    bool marker, bitmap;
    void *data;
} site_t;

typedef struct {
    size_t start;
    double position;
} boundary_t;

struct tsls_clade_panel {
    size_t n, num_sites, width, segments;
    site_t *sites;
    boundary_t *edges;
    /* One label per sample and marker. Each partition is used twice. */
    void *labels;
};

void
tsls_clade_panel_free(tsls_clade_panel_t *p)
{
    size_t j;
    if (p != NULL) {
        if (p->sites != NULL) {
            for (j = 0; j < p->num_sites; j++) {
                free(p->sites[j].data);
            }
        }
        free(p->sites);
        free(p->edges);
        free(p->labels);
        free(p);
    }
}

static int
encode_site(site_t *s, const tsls_index_t *index, size_t j, const tsk_tree_t *tree,
    tsls_allele_t *alleles, size_t n)
{
    size_t k, i, ones = 0, words = (n + 63) / 64;
    tsk_id_t u, a;
    /* The common one-mutation case needs no scan of the panel when
     * the derived allele is rare. */
    k = index->site_mutations_offset[j];
    s->num_alleles = index->num_alleles[j];
    if (!s->marker && s->num_alleles == 2 && index->site_mutations_offset[j + 1] == k + 1
        && index->mutation_derived_state[k] != index->ancestral_state[j]) {
        u = index->mutation_node[k];
        if (tree->num_samples[u] <= n / 2) {
            s->minor = index->mutation_derived_state[k];
            s->count = tree->num_samples[u];
            s->bitmap = s->count * sizeof(uint32_t) > words * sizeof(uint64_t);
            if (s->count == 0) {
                return 0;
            }
            s->data = s->bitmap ? calloc(words, sizeof(uint64_t))
                                : malloc(s->count * sizeof(uint32_t));
            if (!s->data) {
                return TSLS_ERR_NO_MEMORY;
            }
            a = tree->left_sample[u];
            for (i = 0; i < s->count; i++) {
                if (s->bitmap) {
                    ((uint64_t *) s->data)[a / 64] |= UINT64_C(1) << (a % 64);
                } else {
                    ((uint32_t *) s->data)[i] = (uint32_t) a;
                }
                a = tree->next_sample[a];
            }
            return 0;
        }
    }
    memset(alleles, index->ancestral_state[j], n);
    /* Later mutations overwrite earlier ones, including reversions. */
    for (k = index->site_mutations_offset[j]; k < index->site_mutations_offset[j + 1];
        k++) {
        u = index->mutation_node[k];
        for (a = tree->left_sample[u]; a != TSK_NULL; a = tree->next_sample[a]) {
            alleles[a] = index->mutation_derived_state[k];
            if (a == tree->right_sample[u]) {
                break;
            }
        }
    }
    if (s->marker || s->num_alleles != 2) {
        s->data = malloc(n);
        if (!s->data) {
            return TSLS_ERR_NO_MEMORY;
        }
        memcpy(s->data, alleles, n);
    } else {
        for (i = 0; i < n; i++) {
            ones += (size_t) alleles[i];
        }
        s->minor = (tsls_allele_t) (ones <= n / 2);
        s->count = s->minor ? ones : n - ones;
        s->bitmap = s->count * sizeof(uint32_t) > words * sizeof(uint64_t);
        if (s->bitmap) {
            uint64_t *bits = calloc(words, sizeof(*bits));
            if (!bits) {
                return TSLS_ERR_NO_MEMORY;
            }
            for (i = 0; i < n; i++) {
                if (alleles[i] == s->minor) {
                    bits[i / 64] |= UINT64_C(1) << (i % 64);
                }
            }
            s->data = bits;
        } else if (s->count > 0) {
            uint32_t *ids = malloc(s->count * sizeof(*ids));
            if (!ids) {
                return TSLS_ERR_NO_MEMORY;
            }
            k = 0;
            for (i = 0; i < n; i++) {
                if (alleles[i] == s->minor) {
                    ids[k++] = (uint32_t) i;
                }
            }
            s->data = ids;
        }
    }
    return 0;
}

/* Walk the linked sample list of each maximal clade once. An internal
 * sample whose own subtree exceeds the bound forms a singleton. */
static void
partition(tsls_clade_panel_t *p, const tsk_tree_t *tree, size_t marker, size_t limit,
    uint32_t *labels)
{
    size_t i, offset = marker * p->n;
    tsk_id_t u, v, a;
    uint32_t group = 0;
    memset(labels, 0xff, p->n * sizeof(*labels));
    for (i = 0; i < p->n; i++) {
        if (labels[i] != UINT32_MAX) {
            continue;
        }
        u = tree->tree_sequence->samples[i];
        if (tree->num_samples[u] > limit) {
            labels[i] = group;
        } else {
            while ((v = tree->parent[u]) != TSK_NULL && tree->num_samples[v] <= limit) {
                u = v;
            }
            for (a = tree->left_sample[u];; a = tree->next_sample[a]) {
                labels[a] = group;
                if (a == tree->right_sample[u]) {
                    break;
                }
            }
        }
        group++;
    }
    if (p->n <= UINT16_MAX) {
        uint16_t *dest = p->labels;
        for (i = 0; i < p->n; i++) {
            dest[offset + i] = (uint16_t) labels[i];
        }
    } else {
        memcpy((uint32_t *) p->labels + offset, labels, p->n * sizeof(*labels));
    }
}

int
tsls_clade_panel_init(tsls_clade_panel_t **out, const tsls_index_t *index,
    const double *x, const uint8_t *markers, size_t limit)
{
    int ret = TSLS_ERR_NO_MEMORY, status;
    tsls_clade_panel_t *p = calloc(1, sizeof(*p));
    tsk_tree_t tree = { 0 };
    uint32_t *labels = NULL;
    tsls_allele_t *alleles = NULL;
    size_t j, i, k = 0, m = index->num_sites, n = index->tree_sequence->num_samples;
    size_t stride = n <= UINT16_MAX ? sizeof(uint16_t) : sizeof(uint32_t);
    *out = NULL;
    if (!p) {
        goto out;
    }
    p->n = n;
    p->num_sites = m;
    for (j = 0; j < m; j++) {
        if (!isfinite(x[j]) || (j && x[j] < x[j - 1]) || !isfinite(x[j] - x[0])) {
            ret = TSLS_ERR_BAD_PARAM_VALUE;
            goto out;
        }
        if (markers[j]) {
            k++;
        }
        p->width = TSK_MAX(p->width, index->num_alleles[j]);
    }
    if (!limit || !n || !k) {
        ret = TSLS_ERR_BAD_PARAM_VALUE;
        goto out;
    }
    p->segments = 2 * k;
    p->sites = calloc(m, sizeof(*p->sites));
    p->edges = calloc(2 * k + 1, sizeof(*p->edges));
    p->labels = calloc(k, n * stride);
    labels = calloc(n, sizeof(*labels));
    alleles = malloc(n);
    if (!p->sites || !p->edges || !p->labels || !labels || !alleles) {
        goto out;
    }
    p->edges[0].position = x[0];
    p->edges[2 * k] = (boundary_t) { m, x[m - 1] };
    k = 0;
    for (j = 0; j < m; j++) {
        p->sites[j].marker = markers[j] != 0;
        p->sites[j].position = x[j];
        if (markers[j]) {
            if (k) {
                double left = p->edges[2 * k - 1].position;
                double mid = left + (x[j] - left) * 0.5;
                i = p->edges[2 * k - 1].start + 1;
                while (i < j && x[i] < mid) {
                    i++;
                }
                p->edges[2 * k] = (boundary_t) { i, mid };
            }
            p->edges[2 * k + 1] = (boundary_t) { j, x[j] };
            k++;
        }
    }
    k = 0;
    if (tsk_tree_init(&tree, index->tree_sequence, TSK_SAMPLE_LISTS) != 0) {
        goto out;
    }
    for (status = tsk_tree_first(&tree); status == 1; status = tsk_tree_next(&tree)) {
        for (i = 0; i < tree.sites_length; i++) {
            j = (size_t) tree.sites[i].id;
            if (markers[j]) {
                partition(p, &tree, k++, limit, labels);
            }
            if (encode_site(&p->sites[j], index, j, &tree, alleles, n)) {
                goto out;
            }
        }
    }
    if (status < 0) {
        goto out;
    }
    *out = p;
    p = NULL;
    ret = 0;
out:
    tsk_tree_free(&tree);
    free(labels);
    free(alleles);
    tsls_clade_panel_free(p);
    return ret;
}

typedef struct {
    double stay, local, global;
} transition_t;

typedef struct {
    const tsls_clade_panel_t *panel;
    const tsls_allele_t *h;
    const double *mu;
    double g, l;
    uint32_t *group;
    size_t bins;
    double *count, *left, *right;
} run_t;

static inline transition_t
transition(const run_t *r, double d)
{
    double a = exp(-r->g * d);
    return (
        transition_t) { a * exp(-r->l * d), -a * expm1(-r->l * d), -expm1(-r->g * d) };
}

static void
load_partition(run_t *r, size_t j)
{
    size_t i, n = r->panel->n, offset = j / 2 * n;
    const void *labels = r->panel->labels;
    if (n <= UINT16_MAX) {
        const uint16_t *src = labels;
        for (i = 0; i < n; i++) {
            r->group[i] = src[offset + i];
        }
    } else {
        memcpy(r->group, (const uint32_t *) labels + offset, n * sizeof(*r->group));
    }
    memset(r->count, 0, n * sizeof(*r->count));
    r->bins = 0;
    for (i = 0; i < n; i++) {
        uint32_t a = r->group[i];
        r->bins = TSK_MAX(r->bins, (size_t) a + 1);
        r->count[a]++;
    }
}

static void
average(const run_t *r, const double *v, double *means)
{
    size_t i;
    memset(means, 0, r->bins * sizeof(double));
    for (i = 0; i < r->panel->n; i++) {
        means[r->group[i]] += v[i];
    }
    for (i = 0; i < r->bins; i++) {
        means[i] /= r->count[i];
    }
}

/* Both messages are rescaled to mean one at each observation. */
static inline double
at(transition_t t, double v, double mean)
{
    return t.stay * v + t.local * mean + t.global;
}

static double
emit(const run_t *r, size_t j, double *v)
{
    size_t i, n = r->panel->n, s = r->panel->edges[j].start;
    const site_t *site = &r->panel->sites[s];
    const tsls_allele_t *alleles = site->data;
    double sum = 0, match = 1 - (double) (site->num_alleles - 1) * r->mu[s];
    if (r->h[s] == TSLS_MISSING_DATA) {
        return 1;
    }
    for (i = 0; i < n; i++) {
        v[i] *= alleles[i] == r->h[s] ? match : r->mu[s];
        sum += v[i];
    }
    if (sum > 0) {
        double scale = (double) n / sum;
        if (isfinite(scale)) {
            for (i = 0; i < n; i++) {
                v[i] *= scale;
            }
        } else {
            for (i = 0; i < n; i++) {
                v[i] = v[i] / sum * (double) n;
            }
        }
    }
    return sum / (double) n;
}

static inline unsigned
lowest_bit(uint64_t bits)
{
#ifdef __GNUC__
    return (unsigned) __builtin_ctzll(bits);
#else
    unsigned i = 0;
    while ((bits & 1) == 0) {
        bits >>= 1;
        i++;
    }
    return i;
#endif
}

static inline double
mass(const run_t *r, const double *f, const double *b, transition_t left,
    transition_t right, size_t i)
{
    uint32_t a = r->group[i];
    return at(left, f[i], r->left[a]) * at(right, b[i], r->right[a]);
}

/* The normalising constant f' P(d) b is shared by every site in the
 * segment, since P(t) P(d-t) = P(d). Visit only carriers where possible. */
static void
bridge(const run_t *r, size_t j, const double *f, const double *b, double total,
    const double *at_start, double *output)
{
    const tsls_clade_panel_t *p = r->panel;
    size_t s, i;
    for (s = p->edges[j].start; s < p->edges[j + 1].start; s++) {
        const site_t *site = &p->sites[s];
        double *row = output + s * p->width;
        transition_t left = transition(r, site->position - p->edges[j].position);
        transition_t right = transition(r, p->edges[j + 1].position - site->position);
        double sum = 0;
        if (site->marker && site->num_alleles == 2) {
            const tsls_allele_t *a = site->data;
            for (i = 0; i < p->n; i++) {
                sum += a[i] * f[i] * at_start[i];
            }
            row[1] = sum / total;
            row[0] = 1 - row[1];
        } else if (site->num_alleles != 2) {
            const tsls_allele_t *a = site->data;
            for (i = 0; i < p->n; i++) {
                row[(size_t) a[i]] += mass(r, f, b, left, right, i);
            }
            for (i = 0; i < site->num_alleles; i++) {
                row[i] /= total;
            }
        } else {
            if (site->bitmap) {
                const uint64_t *words = site->data;
                for (i = 0; i < (p->n + 63) / 64; i++) {
                    uint64_t bits = words[i];
                    while (bits) {
                        sum += mass(r, f, b, left, right, i * 64 + lowest_bit(bits));
                        bits &= bits - 1;
                    }
                }
            } else {
                const uint32_t *ids = site->data;
                for (i = 0; i < site->count; i++) {
                    sum += mass(r, f, b, left, right, ids[i]);
                }
            }
            row[(size_t) site->minor] = sum / total;
            row[1 - site->minor] = 1 - sum / total;
        }
    }
}

static int
advance(run_t *r, size_t j, double *v, double *save, double *norm)
{
    size_t i, n = r->panel->n;
    const boundary_t *edges = r->panel->edges;
    transition_t t = transition(r, edges[j + 1].position - edges[j].position);
    if (j % 2 == 0) {
        load_partition(r, j);
    } else {
        norm[edges[j].start] = emit(r, j, v);
        if (!(norm[edges[j].start] > 0)) {
            return TSLS_ERR_MATCH_IMPOSSIBLE;
        }
    }
    if (save) {
        memcpy(save, v, n * sizeof(double));
    }
    average(r, v, r->left);
    if (save) {
        memcpy(save + n, r->left, r->bins * sizeof(double));
    }
    for (i = 0; i < n; i++) {
        v[i] = at(t, v[i], r->left[r->group[i]]);
    }
    return 0;
}

static int
reverse_segment(
    run_t *r, size_t j, const double *f, double *b, double *tmp, double *output)
{
    size_t i;
    const boundary_t *edges = r->panel->edges;
    transition_t t = transition(r, edges[j + 1].position - edges[j].position);
    double total = 0;
    if (j % 2) {
        load_partition(r, j);
    }
    average(r, b, r->right);
    for (i = 0; i < r->panel->n; i++) {
        tmp[i] = at(t, b[i], r->right[r->group[i]]);
        total += f[i] * tmp[i];
    }
    if (!(total > 0)) {
        return TSLS_ERR_MATCH_IMPOSSIBLE;
    }
    if (edges[j].start < edges[j + 1].start) {
        memcpy(r->left, f + r->panel->n, r->bins * sizeof(double));
        bridge(r, j, f, b, total, tmp, output);
    }
    if (j % 2 && !(emit(r, j, tmp) > 0)) {
        return TSLS_ERR_MATCH_IMPOSSIBLE;
    }
    return 0;
}

int
tsls_clade_run(const tsls_clade_panel_t *p, const tsls_allele_t *h, const double *mu,
    double g, double l, double *norm, double *output)
{
    size_t i, j, start, end, n = p->n;
    /* Even blocks keep the two halves of each partition together. */
    size_t block = 2 * (size_t) ceil(sqrt((double) p->segments) / 2);
    size_t checkpoints = (p->segments + block - 1) / block;
    double *work, *saved, *replay, *f, *b, *tmp;
    int ret = TSLS_ERR_NO_MEMORY;
    run_t r = { .panel = p, .h = h, .mu = mu, .g = g, .l = l };
    if (!isfinite(g) || !isfinite(l) || g < 0 || l < 0) {
        return TSLS_ERR_BAD_PARAM_VALUE;
    }
    for (i = 0; i < p->num_sites; i++) {
        const site_t *s = &p->sites[i];
        if (h[i] != TSLS_MISSING_DATA && (h[i] < 0 || (size_t) h[i] >= s->num_alleles)) {
            return TSLS_ERR_BAD_HAPLOTYPE_ALLELE;
        }
        if (!s->marker && h[i] != TSLS_MISSING_DATA) {
            return TSLS_ERR_OBSERVED_NONMARKER;
        }
        if (!isfinite(mu[i]) || mu[i] < 0 || mu[i] > 1
            || (double) (s->num_alleles - 1) * mu[i] > 1) {
            return TSLS_ERR_BAD_PARAM_VALUE;
        }
        norm[i] = 1;
    }
    memset(output, 0, p->num_sites * p->width * sizeof(double));
    work = calloc(checkpoints + 2 * block + 6, n * sizeof(double));
    r.group = calloc(n, sizeof(*r.group));
    if (!work || !r.group) {
        goto out;
    }
    f = work;
    b = f + n;
    tmp = b + n;
    r.left = tmp + n;
    r.right = r.left + n;
    r.count = r.right + n;
    saved = r.count + n;
    replay = saved + checkpoints * n;
    for (i = 0; i < n; i++) {
        f[i] = b[i] = 1;
    }
    for (j = 0; j < p->segments; j++) {
        if (j % block == 0) {
            memcpy(saved + j / block * n, f, n * sizeof(double));
            if (j / block + 1 == checkpoints) {
                break;
            }
        }
        ret = advance(&r, j, f, NULL, norm);
        if (ret) {
            goto out;
        }
    }
    for (end = p->segments; end > 0; end = start) {
        start = (end - 1) / block * block;
        memcpy(f, saved + start / block * n, n * sizeof(double));
        for (j = start; j < end; j++) {
            ret = advance(&r, j, f, replay + 2 * (j - start) * n, norm);
            if (ret) {
                goto out;
            }
        }
        for (j = end; j > start; j--) {
            ret = reverse_segment(
                &r, j - 1, replay + 2 * (j - 1 - start) * n, b, tmp, output);
            if (ret) {
                goto out;
            }
            double *swap = b;
            b = tmp;
            tmp = swap;
        }
    }
    ret = 0;
out:
    free(work);
    free(r.group);
    return ret;
}
