/* Private implementation, included after the diploid mixture routines.
 * A row consists of the donor itself, the post-map subtree sum, then an
 * affine map on the children and donor. The last coordinate is implicit
 * one (subtree size for sums). Store only w rows of a (w+1)-square map.
 * A null map (all zeros) is NOT identity: rank reduction can erase rows. */
#ifdef TSLS_ARG_STATS
#include <time.h>
#define ARG_STAT(x) x
#else
#define ARG_STAT(x)
#endif
#define ARG_MAX   8
#define ARG_DIM   (ARG_MAX + 1)
#define ARG_BLOCK 1024

typedef struct {
    tsk_id_t parent;
    bool open, broken, saved;
    tsls_allele_t allele;
    int count, height;
    double *data;
} arg_node_t;

typedef struct {
    size_t rank;
    bool anchored;
    double weight[ARG_MAX];
    size_t begin;
} arg_cut_t;

typedef struct {
    const tsls_index_t *index;
    int model;
    size_t w, stride;
    tsk_tree_position_t tp;
    tsls_children_t children;
    tsk_id_t root, *dirty, num_dirty;
    arg_node_t *node;
    bool recording, reverse, failed;
#ifdef TSLS_ARG_STATS
    size_t donors, paths, edges, crosses, replay, topology;
    clock_t ticks;
#endif
    double *log;
    size_t used, capacity;
    double lost[ARG_MAX];
    tsls_diploid_t dip;
    tsls_diploid_branch_t branches[ARG_MAX];
    double scratch[4 * ARG_MAX], products[3 * ARG_MAX * ARG_MAX];
} arg_tree_t;

static void
arg_identity(double *a, size_t w)
{
    size_t i;
    memset(a, 0, w * (w + 1) * sizeof(double));
    for (i = 0; i < w; i++)
        a[i * (w + 1) + i] = 1;
}

static void
arg_apply(double *x, const double *a, size_t w, int count)
{
    if (w == 1) {
        x[0] = a[0] * x[0] + a[1] * count;
        return;
    }
    double tmp[ARG_MAX];
    size_t i, j;
    for (i = 0; i < w; i++, a += w + 1) {
        tmp[i] = a[w] * count;
        for (j = 0; j < w; j++)
            tmp[i] += a[j] * x[j];
    }
    memcpy(x, tmp, w * sizeof(double));
}

/* Apply to an entire unopened subtree. Its raw cross products remain
 * valid until we expose its children, even if a is singular. */
static void
arg_compose(double *row, const double *a, size_t w, int count)
{
    double tmp[ARG_MAX * ARG_DIM];
    double *b = row + 2 * w;
    size_t i, j, k, d = w + 1;
    arg_apply(row + w, a, w, count);
    if (w == 1) {
        b[0] *= a[0];
        b[1] = a[0] * b[1] + a[1];
        return;
    }
    for (i = 0; i < w; i++, a += d) {
        double *t = tmp + i * d;
        memset(t, 0, d * sizeof(double));
        t[w] = a[w];
        for (k = 0; k < w; k++) {
            if (a[k] != 0) {
                for (j = 0; j < d; j++)
                    t[j] += a[k] * b[k * d + j];
            }
        }
    }
    memcpy(b, tmp, w * d * sizeof(double));
}

/* Add A C B^T, including the two margins and subtree size. */
static void
arg_cross(const arg_tree_t *t, const arg_node_t *v, double *out)
{
    size_t i, j, k, w = t->w, d = w + 1;
    double tmp[ARG_DIM * ARG_DIM] = { 0 };
    const double *a = v->data + 2 * w, *b = a + t->stride, *c = v->data + 2 * t->stride;
    if (w == 1) {
        double x = a[0] * c[0] + a[1] * c[2];
        double y = a[0] * c[1] + a[1] * c[3];
        out[0] += x * b[0] + y * b[1];
        out[1] += y;
        out[2] += c[2] * b[0] + c[3] * b[1];
        out[3] += c[3];
        return;
    }
    for (i = 0; i < w; i++) {
        for (k = 0; k < d; k++) {
            if (a[i * d + k] != 0) {
                for (j = 0; j < d; j++)
                    tmp[i * d + j] += a[i * d + k] * c[k * d + j];
            }
        }
    }
    memcpy(tmp + w * d, c + w * d, d * sizeof(double));
    for (i = 0; i < d; i++) {
        for (j = 0; j < w; j++) {
            double x = 0;
            for (k = 0; k < d; k++)
                x += tmp[i * d + k] * b[j * d + k];
            out[i * d + j] += x;
        }
        out[i * d + w] += tmp[i * d + w];
    }
}

static void
arg_outer(const arg_tree_t *t, const arg_node_t *v, double *out)
{
    size_t i, j, w = t->w;
    const double *f = v->data, *b = f + t->stride;
    for (i = 0; i <= w; i++) {
        double x = i == w ? 1 : f[i];
        for (j = 0; j < w; j++)
            out[i * (w + 1) + j] += x * b[j];
        out[i * (w + 1) + w] += x;
    }
}

/* A star can expose the whole panel at each observation. Bound the
 * operation log to 1 GiB and retry with the direct solver if necessary. */
static bool
arg_reserve(arg_tree_t *t, size_t extra)
{
    const size_t limit = 128 * 1024 * 1024;
    size_t need = t->used + extra;
    if (need > limit)
        return false;
    if (need > t->capacity) {
        size_t cap = TSK_MAX(need, t->capacity + t->capacity / 2 + 4096);
        cap = TSK_MIN(cap, limit);
        double *p = realloc(t->log, cap * sizeof(double));
        if (p == NULL)
            return false;
        t->log = p;
        t->capacity = cap;
    }
    return true;
}

static void
arg_save(arg_tree_t *t, tsk_id_t u)
{
    arg_node_t *v = &t->node[u];
    size_t size = t->stride + 2;
    if (t->reverse || v->saved || t->failed)
        return;
    if (!t->recording) {
        /* Measure the log before choosing checkpoint boundaries. */
        t->used += size;
        v->saved = true;
        return;
    }
    if (!arg_reserve(t, size)) {
        t->failed = true;
        return;
    }
    t->log[t->used] = u;
    t->log[t->used + 1] = v->count;
    memcpy(t->log + t->used + 2, v->data, t->stride * sizeof(double));
    t->used += size;
    v->saved = true;
}

static void
arg_push(arg_tree_t *t, tsk_id_t u, bool back)
{
    arg_node_t *v = &t->node[u];
    size_t off = back ? t->stride : 0, w = t->w;
    double *row = v->data + off, *a = row + 2 * w;
    tsk_id_t c;
    if (u != t->root)
        arg_apply(row, a, w, 1);
    for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c]) {
        arg_node_t *child = &t->node[c];
        if (v->open) {
            arg_save(t, c);
        }
        arg_compose(child->data + off, a, w, child->count);
    }
    arg_identity(a, w);
}

/* Open each ancestor at most once across all breakpoints and mutations
 * between consecutive sites. Newly linked edges have both ends open. */
static void
arg_open(arg_tree_t *t, tsk_id_t u)
{
    arg_node_t *v = &t->node[u];
    if (v->open)
        return;
    if (v->parent != TSK_NULL)
        arg_open(t, v->parent);
    v->open = true;
    t->dirty[t->num_dirty++] = u;
    if (v->data != NULL) {
        arg_save(t, u);
        arg_push(t, u, t->reverse);
    }
}

static void
arg_pull(arg_tree_t *t, tsk_id_t u, bool cross)
{
    arg_node_t *v = &t->node[u];
    size_t i, w = t->w;
    double *f = v->data, *b = f + t->stride, *p = b + t->stride;
    tsk_id_t c;
    v->height = 1;
    v->count = u != t->root;
    memcpy(f + w, f, w * sizeof(double));
    if (cross) {
        memcpy(b + w, b, w * sizeof(double));
        memset(p, 0, (w + 1) * (w + 1) * sizeof(double));
        if (u != t->root)
            arg_outer(t, v, p);
    }
    for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c]) {
        arg_node_t *child = &t->node[c];
        double *x = child->data;
        if (child->open)
            arg_pull(t, c, cross);
        v->count += child->count;
        v->height = TSK_MAX(v->height, child->height + 1);
        for (i = w; i < 2 * w; i++)
            f[i] += x[i];
        if (cross) {
            for (i = w; i < 2 * w; i++)
                b[i] += x[t->stride + i];
            ARG_STAT(t->crosses++);
            arg_cross(t, child, p);
        }
    }
    /* The restored map acts on the raw sum. Keep the cross product
     * underneath both maps until this subtree contributes to its parent. */
    if (cross)
        arg_apply(f + w, f + 2 * w, w, v->count);
}

static void
arg_close(arg_tree_t *t)
{
    while (t->num_dirty > 0) {
        tsk_id_t u = t->dirty[--t->num_dirty], c;
        arg_node_t *v = &t->node[u];
        v->open = v->broken = v->saved = false;
        v->allele = TSLS_MISSING_DATA;
        for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c])
            t->node[c].saved = false;
        if (u != t->root && v->parent == TSK_NULL) {
            free(v->data);
            v->data = NULL;
            v->count = 0;
        }
    }
}

static bool
arg_allocate(arg_tree_t *t, arg_node_t *v)
{
    size_t d = t->w + 1;
    v->data = calloc(2 * t->stride + d * d, sizeof(double));
    if (v->data == NULL)
        return false;
    arg_identity(v->data + 2 * t->w, t->w);
    arg_identity(v->data + t->stride + 2 * t->w, t->w);
    return true;
}

/* Roots are children of a donor-free virtual root. Isolation counts
 * only after a complete boundary, including trees containing no sites. */
static bool
arg_move(arg_tree_t *t, tsk_id_t site, bool expose)
{
    tsk_tree_position_t *tp = &t->tp;
    double pos = t->index->sites_position[site];
    tsk_id_t j, k, p, c, u;
    int dir;
    size_t i;
    ARG_STAT(clock_t before = clock());
    while (
        tp->index == TSK_NULL || pos < tp->interval.left || pos >= tp->interval.right) {
        dir = tp->index == TSK_NULL || pos >= tp->interval.right ? 1 : -1;
        if (!(dir == 1 ? tsk_tree_position_next(tp) : tsk_tree_position_prev(tp)))
            return false;
        const tsls_edge_t *out = tsls_index_get_edges(t->index, tp->out.order);
        const tsls_edge_t *in = tsls_index_get_edges(t->index, tp->in.order);
        for (j = tp->out.start; j != tp->out.stop; j += dir) {
            ARG_STAT(t->edges++);
            p = out[j].parent;
            c = out[j].child;
            if (expose)
                arg_open(t, c);
            tsls_children_unlink(&t->children, p, c);
            tsls_children_link(&t->children, t->root, c);
            t->node[c].parent = t->root;
        }
        for (j = tp->in.start; j != tp->in.stop; j += dir) {
            ARG_STAT(t->edges++);
            p = in[j].parent;
            c = in[j].child;
            if (expose) {
                arg_open(t, p);
                arg_open(t, c);
            }
            if (t->node[p].parent == TSK_NULL) {
                tsls_children_link(&t->children, t->root, p);
                t->node[p].parent = t->root;
            }
            if (t->node[c].parent != TSK_NULL)
                tsls_children_unlink(&t->children, t->root, c);
            tsls_children_link(&t->children, p, c);
            t->node[c].parent = p;
        }
        for (j = tp->out.start; j != tp->out.stop; j += dir) {
            for (k = 0; k < 2; k++) {
                u = k == 0 ? out[j].parent : out[j].child;
                arg_node_t *v = &t->node[u];
                if (v->parent == t->root && t->children.first[u] == TSK_NULL) {
                    tsls_children_unlink(&t->children, t->root, u);
                    v->parent = TSK_NULL;
                    if (!expose) {
                        free(v->data);
                        v->data = NULL;
                    } else if (!v->broken && v->data != NULL) {
                        if (!t->reverse) {
                            for (i = 0; i < t->w; i++)
                                t->lost[i] += v->data[i];
                        }
                        v->broken = true;
                    }
                }
            }
        }
    }
    ARG_STAT(t->ticks += clock() - before);
    if (expose) {
        for (j = 0; j < t->num_dirty; j++) {
            arg_node_t *v = &t->node[t->dirty[j]];
            if (v->parent != TSK_NULL && (v->data == NULL || v->broken)) {
                if (v->data == NULL && !arg_allocate(t, v))
                    return false;
                memset(v->data + (t->reverse ? t->stride : 0), 0, t->w * sizeof(double));
                v->broken = true;
            }
        }
    }
    return true;
}

typedef struct {
    double mass[2][ARG_MAX], count[2];
    double map[2][ARG_MAX * ARG_DIM];
    double cross[2][ARG_DIM * ARG_DIM];
} arg_site_t;

/* The exposed paths partition all donors into singleton internal nodes
 * and unopened subtrees. Each part inherits its closest mutation. */
static void
arg_visit(arg_tree_t *t, tsk_id_t u, int a, arg_site_t *s, bool apply, int depth)
{
    arg_node_t *v = &t->node[u];
    size_t i, w = t->w;
    tsk_id_t c;
    if (depth > 512) {
        t->failed = true;
        return;
    }
    if (v->allele != TSLS_MISSING_DATA)
        a = v->allele;
    if (u != t->root) {
        double *row = v->data + (t->reverse ? t->stride : 0);
        if (apply) {
            ARG_STAT(t->donors += (size_t) v->open);
            if (v->open)
                arg_apply(row, s->map[a], w, 1);
            else
                arg_compose(row, s->map[a], w, v->count);
        } else {
            if (!v->open)
                row += w;
            for (i = 0; i < w; i++)
                s->mass[a][i] += row[i];
            s->count[a] += v->open ? 1 : v->count;
            if (t->reverse) {
                if (v->open)
                    arg_outer(t, v, s->cross[a]);
                else {
                    ARG_STAT(t->crosses++);
                    arg_cross(t, v, s->cross[a]);
                }
            }
        }
    }
    if (v->open) {
        for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c])
            arg_visit(t, c, a, s, apply, depth + 1);
    }
}

static void
arg_mark(arg_tree_t *t, tsk_id_t site)
{
    const tsls_index_t *idx = t->index;
    tsk_size_t j;
    for (j = idx->site_mutations_offset[site]; j < idx->site_mutations_offset[site + 1];
        j++) {
        tsk_id_t u = idx->mutation_node[j];
        if (t->node[u].parent != TSK_NULL) {
            arg_open(t, u);
            t->node[u].allele = idx->mutation_derived_state[j];
        }
    }
}

/* Compile exactly the same ordered branches as the row solver. */
static bool
arg_maps(arg_tree_t *t, arg_site_t *s, tsls_diploid_mixture_t *mix, tsls_allele_t g,
    double mu, double *norm)
{
    size_t i, h, a, w = t->w, r = mix->rank;
    if (w == 1) {
        *norm = 0;
        for (a = 0; a < 2; a++) {
            s->map[a][0] = emission_probability((tsls_allele_t) a, g, mu, 2);
            *norm += s->mass[a][0] * s->map[a][0];
        }
        if (!(*norm > 0))
            return false;
        for (a = 0; a < 2; a++)
            s->map[a][0] /= *norm;
    } else if (g == TSLS_MISSING_DATA && tsls_model_is_conserving(t->model)) {
        *norm = (1 - mu) * (1 - mu);
        for (a = 0; a < 2; a++)
            arg_identity(s->map[a], w);
    } else {
        size_t count = g == 1 && mix->anchored ? 2 * r : r;
        for (a = 0; a < 2; a++)
            memcpy(t->scratch + a * 2 * r, s->mass[a], 2 * r * sizeof(double));
        if (tsls_diploid_observe(&t->dip, NULL, mix, g, mu, norm) != 0)
            return false;
        size_t group = count / mix->rank;
        for (i = 0; i < count; i++) {
            const tsls_diploid_branch_t *br = &t->branches[i];
            for (h = 0; h < 2; h++) {
                size_t k = (2 * (i / group) + h) * (w + 1) + br->source[h];
                for (a = 0; a < 2; a++)
                    s->map[a][k] += br->scale[a][h];
            }
        }
    }
    return *norm > 0 && isfinite(*norm);
}

static bool
arg_forward(arg_tree_t *t, tsk_id_t j, tsls_allele_t g, double rho, double mu,
    tsls_diploid_mixture_t *mix, double *nf, arg_cut_t *cut)
{
    arg_site_t s = { 0 };
    size_t i, k, a, w = t->w;
    int anc = t->index->ancestral_state[j];
    double n = tsls_model_num_nodes(t->index, t->model, j);
    double shift[ARG_MAX], *sum = t->node[t->root].data + w;
    bool conserving = tsls_model_is_conserving(t->model);
    memset(t->lost, 0, sizeof(t->lost));
    arg_open(t, t->root);
    if (!arg_move(t, j, true))
        return false;
    ARG_STAT(t->topology += (size_t) t->num_dirty);
    ARG_STAT(tsk_id_t opened = t->num_dirty);
    arg_mark(t, j);
    ARG_STAT(t->paths += (size_t) (t->num_dirty - opened));
    ARG_STAT(if (t->recording) t->replay += (size_t) t->num_dirty);
    if (t->failed)
        return false;
    arg_visit(t, t->root, anc, &s, false, 0);
    if (t->failed)
        return false;
    for (i = 0; i < w; i++) {
        double total = conserving && w > 1 ? 1 : sum[i];
        shift[i] = (rho * total + (conserving ? (1 - rho) * t->lost[i] : 0)) / n;
        for (a = 0; a < 2; a++)
            s.mass[a][i] = (1 - rho) * s.mass[a][i] + shift[i] * s.count[a];
    }
    if (!arg_maps(t, &s, mix, g, mu, nf))
        return false;
    for (a = 0; a < 2; a++) {
        for (i = 0; i < w; i++) {
            double *row = s.map[a] + i * (w + 1);
            for (k = 0; k < w; k++) {
                row[w] += row[k] * shift[k];
                row[k] *= 1 - rho;
            }
        }
    }
    arg_visit(t, t->root, anc, &s, true, 0);
    arg_pull(t, t->root, false);
    /* Bound recursion even if a move grafted a deep unopened subtree. */
    if (t->node[t->root].height > 512)
        return false;
    if (cut != NULL) {
        cut->rank = mix->rank;
        cut->anchored = mix->anchored;
        memcpy(cut->weight, mix->weight, mix->rank * sizeof(double));
        /* Record the open set as well as saved rows. A path through an
         * off-site tree may have no mutations or edges at either site. */
        if (!arg_reserve(t, (size_t) t->num_dirty + 1))
            return false;
        for (tsk_id_t u = 0; u < t->num_dirty; u++)
            t->log[t->used++] = t->dirty[u];
        t->log[t->used++] = t->num_dirty;
    } else {
        t->used += (size_t) t->num_dirty + 1;
    }
    arg_close(t);
    return true;
}

static bool
arg_backward(arg_tree_t *t, tsk_id_t j, tsls_allele_t g, double rho, double mu,
    tsls_diploid_mixture_t *right, double *prob, double *phase, arg_cut_t *cut)
{
    size_t i, k, a, w = t->w, d = w + 1;
    arg_site_t s = { 0 };
    double unused, avg[ARG_MAX] = { 0 }, trans[ARG_MAX * ARG_DIM] = { 0 };
    int anc = t->index->ancestral_state[j];
    double n = tsls_model_num_nodes(t->index, t->model, j);
    size_t num = (size_t) t->log[--t->used];
    tsk_id_t u;
    for (i = 0; i < num; i++)
        arg_open(t, (tsk_id_t) t->log[--t->used]);
    arg_mark(t, j);
    arg_visit(t, t->root, anc, &s, false, 0);
    if (t->failed)
        return false;
    if (w == 1) {
        double total = s.cross[0][0] + s.cross[1][0];
        if (!(total > 0) || !isfinite(total))
            return false;
        for (a = 0; a < 2; a++)
            prob[a] = s.cross[a][0] / total;
    } else {
        tsls_diploid_mixture_t left = { cut->rank, cut->anchored, cut->weight };

        size_t width = 2 * right->rank;
        for (a = 0; a < 2; a++) {
            for (i = 0; i < 2 * left.rank; i++) {
                double *dst = t->products + w * w + (a * 2 * left.rank + i) * width;
                memcpy(dst, s.cross[a] + i * d, width * sizeof(double));
            }
        }
        if (tsls_diploid_posterior(
                &t->dip, j, false, true, NULL, NULL, &left, right, g, prob, phase)
            != 0)
            return false;
    }
    if (!isfinite(prob[0])
        || (phase != NULL
            && (!isfinite(*phase) || !isfinite(prob[1]) || !isfinite(prob[2]))))
        return false;
    if (j == 0)
        return true;
    if (!arg_maps(t, &s, right, g, mu, &unused))
        return false;
    for (a = 0; a < 2; a++) {
        arg_apply(s.mass[a], s.map[a], w, 0);
        for (i = 0; i < w; i++)
            avg[i] += s.mass[a][i] / n;
    }
    arg_visit(t, t->root, anc, &s, true, 0);
    if (!arg_move(t, j - 1, true))
        return false;
    if (tsls_model_is_conserving(t->model)) {
        for (u = 0; u < t->num_dirty; u++) {
            arg_node_t *v = &t->node[t->dirty[u]];
            if (v->broken && v->parent != TSK_NULL)
                memcpy(v->data + t->stride, avg, w * sizeof(double));
        }
    }
    for (k = cut->begin; k < t->used; k += t->stride + 2) {
        arg_node_t *v = &t->node[(tsk_id_t) t->log[k]];
        v->count = (int) t->log[k + 1];
        memcpy(v->data, t->log + k + 2, t->stride * sizeof(double));
    }
    t->used = cut->begin;
    arg_pull(t, t->root, true);
    /* A returning donor already holds avg, hence (1-rho)avg+rho avg
     * implements the conserving forced switch without a special map. */
    for (i = 0; i < w; i++) {
        trans[i * d + i] = 1 - rho;
        trans[i * d + w] = rho * avg[i];
    }
    arg_compose(t->node[t->root].data + t->stride, trans, w, t->node[t->root].count);
    arg_close(t);
    return true;
}

typedef struct {
    double *rows;
    arg_cut_t mix;
    tsk_id_t start;
} arg_checkpoint_t;

/* Flatten only at block boundaries. Node IDs make a checkpoint independent
 * of sibling order after walking the edge indexes in reverse. */
static void
arg_flatten(arg_tree_t *t, tsk_id_t u, double **rows, bool back)
{
    size_t w = t->w;
    tsk_id_t c;
    arg_push(t, u, back);
    if (u != t->root) {
        *(*rows)++ = u;
        memcpy(*rows, t->node[u].data + (back ? t->stride : 0), w * sizeof(double));
        *rows += w;
    }
    for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c])
        arg_flatten(t, c, rows, back);
}

static bool
arg_reset(arg_tree_t *t, tsk_id_t u, bool back, double initial, int depth)
{
    arg_node_t *v = &t->node[u];
    size_t i, w = t->w;
    tsk_id_t c;
    if (depth > 512)
        return false;
    if (v->data == NULL && !arg_allocate(t, v))
        return false;
    double *row = v->data + (back ? t->stride : 0);
    arg_identity(row + 2 * w, w);
    if (initial >= 0) {
        for (i = 0; i < w; i++)
            row[i] = u != t->root && i < 2 ? initial : 0;
    }
    v->open = true;
    t->dirty[t->num_dirty++] = u;
    for (c = t->children.first[u]; c != TSK_NULL; c = t->children.next[c]) {
        if (!arg_reset(t, c, back, initial, depth + 1))
            return false;
    }
    return true;
}

static bool
arg_load(arg_tree_t *t, tsk_id_t j, bool back, const double *rows, double initial)
{
    size_t i, w = t->w;
    if (!arg_reset(t, t->root, back, initial, 0))
        return false;
    if (rows != NULL) {
        for (i = 0; i < t->index->num_tree_nodes[j]; i++) {
            tsk_id_t u = (tsk_id_t) *rows++;
            memcpy(t->node[u].data + (back ? t->stride : 0), rows, w * sizeof(double));
            rows += w;
        }
    }
    arg_pull(t, t->root, back);
    arg_close(t);
    return true;
}

static int
arg_smooth(const tsls_index_t *idx, int model, const tsls_allele_t *g, const double *rho,
    const double *mu, size_t w, double *nf, double *prob, double *phase)
{
    arg_tree_t tree = { 0 }, *t = &tree;
    size_t n = idx->num_nodes + 1, i, max_count = 0, blocks = 1, checkpoint_bytes = 0;
    tsk_id_t m = (tsk_id_t) idx->num_sites, j, start, end;
    int ret = -1;
    double lw[ARG_MAX] = { 1 }, rw[ARG_MAX] = { 1 }, *suffix = NULL, *rows;
    tsls_diploid_mixture_t left = { 1, false, lw }, right = { 1, false, rw };
    arg_checkpoint_t *cp = NULL;
    arg_cut_t *cuts = NULL;
    for (j = 0; j < m; j++) {
        if (idx->num_alleles[j] != 2 || idx->num_tree_nodes[j] == 0)
            return -1;
        max_count = TSK_MAX(max_count, idx->num_tree_nodes[j]);
    }
    /* For small panels the contiguous row solver is cheaper. */
#ifndef TSLS_FORCE_ARG
    if (max_count < 4096)
        return -1;
#endif
    t->index = idx;
    t->model = model;
    t->w = w;
    t->stride = w * (w + 3);
    t->root = (tsk_id_t) idx->num_nodes;
    t->dip.state.index = idx;
    t->dip.width = w;
    t->dip.scratch = t->scratch;
    t->dip.branches = t->branches;
    t->dip.overlap = t->products;
    tsk_tree_position_init(&t->tp, idx->tree_sequence, 0);
    cp = calloc(idx->num_sites, sizeof(*cp));
    cuts = calloc(ARG_BLOCK, sizeof(*cuts));
    t->node = calloc(n, sizeof(*t->node));
    t->dirty = malloc(n * sizeof(*t->dirty));
    t->children.first = malloc(3 * n * sizeof(tsk_id_t));
    suffix = malloc(max_count * (w + 1) * sizeof(double));
    if (!cp || !cuts || !t->node || !t->dirty || !t->children.first || !suffix)
        goto out;
    t->children.next = t->children.first + n;
    t->children.prev = t->children.next + n;
    tsls_children_clear(&t->children, n);
    for (i = 0; i < n; i++) {
        t->node[i].parent = TSK_NULL;
        t->node[i].allele = TSLS_MISSING_DATA;
    }
    if (!arg_move(t, 0, false)
        || !arg_load(t, 0, false, NULL, 1 / tsls_model_num_nodes(idx, model, 0)))
        goto out;
    for (j = 0; j < m; j++) {
        /* Leave headroom for a large final edge batch. A site with
         * many intervening trees can cost more than hundreds of others. */
        if (j - cp[blocks - 1].start == ARG_BLOCK || t->used >= 64 * 1024 * 1024) {
            size_t bytes = idx->num_tree_nodes[j - 1] * (w + 1) * sizeof(double);
            arg_checkpoint_t *p = &cp[blocks++];
            p->start = j;
            t->used = 0;
            checkpoint_bytes += bytes;
            if (checkpoint_bytes > (size_t) 3 * 1024 * 1024 * 1024)
                goto out;
            p->rows = malloc(bytes);
            if (!p->rows)
                goto out;
            rows = p->rows;
            arg_flatten(t, t->root, &rows, false);
            p->mix.rank = left.rank;
            p->mix.anchored = left.anchored;
            memcpy(p->mix.weight, lw, sizeof(lw));
        }
        if (!arg_forward(t, j, g[j], rho[j], mu[j], &left, nf + j, NULL))
            goto out;
    }
    t->used = 0;
    size_t block = blocks;
    for (end = m; end > 0; end = start) {
        arg_checkpoint_t *p = &cp[--block];
        start = p->start;
        t->reverse = false;
        if (!arg_move(t, start == 0 ? 0 : start - 1, false))
            goto out;
        if (start == 0) {
            left.rank = 1;
            left.anchored = false;
            lw[0] = 1;
            if (!arg_load(t, 0, false, NULL, 1 / tsls_model_num_nodes(idx, model, 0)))
                goto out;
        } else {
            left.rank = p->mix.rank;
            left.anchored = p->mix.anchored;
            memcpy(lw, p->mix.weight, sizeof(lw));
            if (!arg_load(t, start - 1, false, p->rows, -1))
                goto out;
            free(p->rows);
            p->rows = NULL;
        }
        t->recording = true;
        for (j = start; j < end; j++) {
            arg_cut_t *cut = &cuts[j - start];
            double unused;
            cut->begin = t->used;
            if (!arg_forward(t, j, g[j], rho[j], mu[j], &left, &unused, cut))
                goto out;
        }
        t->recording = false;
        t->reverse = true;
        if (!arg_load(t, end - 1, true, end == m ? NULL : suffix, end == m ? 1 : -1))
            goto out;
        for (j = end - 1; j >= start; j--) {
            if (!arg_backward(t, j, g[j], rho[j], mu[j], &right,
                    prob + (size_t) j * (w == 1 ? 2 : 3),
                    phase == NULL ? NULL : phase + j, &cuts[j - start]))
                goto out;
        }
        if (start > 0) {
            rows = suffix;
            arg_flatten(t, t->root, &rows, true);
        }
    }
    ret = 0;
out:
#ifdef TSLS_ARG_STATS
    fprintf(stderr,
        "width=%zu donors=%zu paths=%zu edges=%zu topology=%zu crosses=%zu "
        "checkpoint_bytes=%zu log_bytes=%zu replay=%zu move_cpu=%g fallback=%d\n",
        w, t->donors, t->paths, t->edges, t->topology, t->crosses, checkpoint_bytes,
        t->capacity * sizeof(double), t->replay, (double) t->ticks / CLOCKS_PER_SEC,
        ret != 0);
#endif
    if (cp != NULL) {
        for (i = 0; i < blocks; i++)
            free(cp[i].rows);
    }
    if (t->node != NULL) {
        for (i = 0; i < n; i++)
            free(t->node[i].data);
    }
    free(suffix);
    free(cp);
    free(cuts);
    free(t->node);
    free(t->dirty);
    free(t->children.first);
    free(t->log);
    tsk_tree_position_free(&t->tp);
    return ret;
}
