// Diploid ARG-LS. Only the extension uses this translation unit. It borrows
// the immutable tsls_index_t. No block allocator objects cross the interface.
#define TSLS_NO_ATOMICS 1
#include "tsls.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
using Ids = std::vector<int>;
using Vec = std::vector<double>;

// Chronological union of sites and edge changes. Sort the node IDs once
// by time so that tree scans need no recursion or child lists.
struct Events {
    int nodes, events, block;
    double g, l, mu;
    bool discrete;
    Ids site, offset, child, parent, mutation;
    const tsk_size_t *moff;
    const int8_t *state, *ancestral, *query;
    double tolerance;
    double *stats;
    Vec x;
    Events(const tsls_index_t &idx, const double *bp, const double *hazard,
        size_t length, double error, double local, bool conserving, int tile)
        : block(tile), g(1 - local), l(local), mu(error), discrete(conserving),
          moff(idx.site_mutations_offset), state(idx.mutation_derived_state),
          ancestral(idx.ancestral_state)
    {
        const auto &tables = *idx.tree_sequence->tables;
        const auto &edges = tables.edges;
        auto ins = tables.indexes.edge_insertion_order;
        auto rem = tables.indexes.edge_removal_order;
        if (!idx.num_sites || !length
            || idx.num_edges > (INT_MAX - 1 - idx.num_sites) / 2
            || idx.num_nodes >= INT_MAX || idx.num_sites >= INT_MAX / 3
            || !(error > 0 && error < 1) || !(local >= 0 && local <= 1)
            || (conserving && local != 0) || tile < 1 || moff[idx.num_sites] >= INT_MAX)
            throw std::invalid_argument("Invalid diploid input size or parameters");
        for (size_t h = 0; h < length; h++) {
            if (!std::isfinite(bp[h]) || !std::isfinite(hazard[h])
                || (h && (bp[h] <= bp[h - 1] || hazard[h] < hazard[h - 1])))
                throw std::invalid_argument("Invalid genetic map");
        }
        Ids order(idx.num_nodes);
        std::iota(order.begin(), order.end(), 0);
        auto time = tables.nodes.time;
        std::stable_sort(
            order.begin(), order.end(), [&](int a, int b) { return time[a] < time[b]; });
        nodes = int(idx.num_nodes);
        Ids rank(nodes);
        for (int i = 0; i < nodes; i++)
            rank[order[i]] = i;
        for (size_t i = 0; i < moff[idx.num_sites]; i++)
            mutation.push_back(rank[idx.mutation_node[i]]);
        size_t a = 0, b = 0, s = 0, h = 0;
        double first = idx.sites_position[0];
        offset.push_back(0);
        child.reserve(2 * idx.num_edges);
        parent.reserve(2 * idx.num_edges);
        while (s < idx.num_sites) {
            double pos = idx.sites_position[s];
            if (s) {
                if (a < idx.num_edges)
                    pos = std::min(pos, edges.left[ins[a]]);
                if (b < idx.num_edges)
                    pos = std::min(pos, edges.right[rem[b]]);
            }
            while (b < idx.num_edges && edges.right[rem[b]] <= pos) {
                auto e = rem[b++];
                if (pos > first) {
                    child.push_back(rank[edges.child[e]]);
                    parent.push_back(~rank[edges.parent[e]]);
                }
            }
            while (a < idx.num_edges && edges.left[ins[a]] <= pos) {
                auto e = ins[a++];
                if (edges.right[e] > first) {
                    child.push_back(rank[edges.child[e]]);
                    parent.push_back(rank[edges.parent[e]]);
                }
            }
            offset.push_back(int(child.size()));
            while (h + 1 < length && bp[h + 1] <= pos)
                h++;
            double value = hazard[h];
            if (h + 1 < length && bp[h] < pos)
                value += (hazard[h + 1] - hazard[h])
                         * ((pos - bp[h]) / (bp[h + 1] - bp[h]));
            x.push_back(value);
            if (idx.sites_position[s] == pos) {
                if (idx.num_alleles[s] != 2 || !idx.num_tree_nodes[s])
                    throw std::invalid_argument(
                        "Expected biallelic sites with donors and diploid calls");
                site.push_back(int(s++));
            } else
                site.push_back(-1);
        }
        events = int(site.size());
    }
};

template <int Rank> struct Solver {
    static constexpr int K = Rank;
    static constexpr int LANES = 2 * K;
    // Fixed-size arrays let the compiler vectorise updates without
    // architecture-specific vector types or alignment assumptions.
    struct V {
        double data[LANES] = {};
        double &
        operator[](int i)
        {
            return data[i];
        }
        double
        operator[](int i) const
        {
            return data[i];
        }
        friend V
        operator/(V a, double b)
        {
            return a /= b;
        }
        V &
        operator+=(const V &y)
        {
            for (int i = 0; i < LANES; i++)
                data[i] += y.data[i];
            return *this;
        }
        V &
        operator/=(double a)
        {
            for (double &v : data)
                v /= a;
            return *this;
        }
        friend V
        operator+(V a, const V &b)
        {
            return a += b;
        }
        friend V
        operator+(V a, double b)
        {
            for (double &v : a.data)
                v += b;
            return a;
        }
        friend V
        operator-(V a, const V &b)
        {
            for (int i = 0; i < LANES; i++)
                a[i] -= b.data[i];
            return a;
        }
        friend V
        operator*(V a, double b)
        {
            for (double &v : a.data)
                v *= b;
            return a;
        }
        friend V
        operator*(double b, V a)
        {
            return a * b;
        }
    };
    using Array = std::vector<V>;
    const Events &z;
    int n, j = -1;
    Ids par, degree, active, count, allele, group, width, core, fixed, size, labels, top;
    std::vector<uint64_t> bits;
    Vec den, survival, clock;
    Array sub, residual, forward, backward, pool, hist;
    double fixed_trace = 0, inside = 0, contraction = 1;
    bool site_based;
    V pending = {};
    bool
    live(int u) const
    {
        return degree[u] || par[u] >= 0;
    }
    void
    list()
    {
        active.clear();
        for (size_t w = 0; w < bits.size(); w++) {
            auto v = bits[w];
            while (v) {
                int bit = 0;
#if defined(__GNUC__)
                bit = __builtin_ctzll(v);
#else
                while (!(v & (uint64_t(1) << bit)))
                    bit++;
#endif
                active.push_back(int(w * 64 + bit));
                v &= v - 1;
            }
        }
        if (active.empty())
            throw std::invalid_argument("Empty marginal tree");
    }
    void
    save(Array &v, Array &snapshot)
    {
        snapshot.resize(active.size());
        for (size_t i = 0; i < active.size(); i++)
            snapshot[i] = v[active[i]];
    }
    void
    decode(int s)
    {
        for (int u : active)
            allele[u] = -1;
        for (size_t k = z.moff[s]; k < z.moff[s + 1]; k++)
            allele[z.mutation[k]] = z.state[k];
        for (auto it = active.rbegin(); it != active.rend(); ++it) {
            int u = *it;
            if (allele[u] < 0)
                allele[u] = par[u] < 0 ? z.ancestral[s] : allele[par[u]];
        }
    }
    // Update just changed edges. Materialise the active list only at tile ends.
    void
    edges(int k, bool right)
    {
        int a = z.offset[k], b = z.offset[k + 1];
        for (int h = a; h < b; h++) {
            int i = right ? h : a + b - 1 - h;
            int u = z.child[i], p = z.parent[i];
            bool add = (p >= 0) == right;
            if (p < 0)
                p = ~p;
            par[u] = add ? p : -1;
            degree[p] += add ? 1 : -1;
            for (int v : { p, u }) {
                auto bit = uint64_t(1) << (v % 64);
                if (live(v))
                    bits[v / 64] |= bit;
                else
                    bits[v / 64] &= ~bit;
            }
        }
    }
    void
    move(int target)
    {
        while (j < target)
            edges(++j, true);
        while (j > target)
            edges(j--, false);
        list();
    }
    // Skeleton = endpoints of edge changes, mutations and their ancestors.
    // Non-skeleton donors have the same nearest skeleton ancestor throughout.
    void
    partition(int lo, int hi)
    {
        core.clear();
        auto add = [&](int u) {
            while (u >= 0 && group[u] < 0) {
                group[u] = 0;
                core.push_back(u);
                u = par[u];
            }
        };
        for (int u : active)
            if (par[u] < 0)
                add(u);
        for (int i = z.offset[lo + 1]; i < z.offset[hi + 1]; i++) {
            add(z.child[i]);
            add(z.parent[i] < 0 ? ~z.parent[i] : z.parent[i]);
        }
        for (int k = lo + 1; k <= hi; k++) {
            int s = z.site[k];
            if (s >= 0)
                for (size_t i = z.moff[s]; i < z.moff[s + 1]; i++)
                    add(z.mutation[i]);
        }
        {
            std::sort(core.begin(), core.end());
            int m = core.size();
            width.assign(m, 1);
            fixed.clear();
            for (int i = 0; i < m; i++)
                group[core[i]] = i;
            for (auto it = active.rbegin(); it != active.rend(); it++) {
                int u = *it;
                if (group[u] < 0) {
                    group[u] = group[par[u]];
                    width[group[u]]++;
                    fixed.push_back(u);
                    count[u] = 1;
                }
            }
            fixed_trace = 0;
            for (auto it = fixed.rbegin(); it != fixed.rend(); it++) {
                int u = *it, p = par[u];
                fixed_trace += count[u] - 1;
                if (core[group[p]] != p)
                    count[p] += count[u];
            }
        }
        int m = core.size();
        size.resize(m);
        labels.resize(m);
        pool.resize(m);
        top.resize(m);
        clock.resize(m);
        survival.assign(m, 1.);
        inside = 0;
    }
    void
    unpack(Array &v, Array &x)
    {
        x.resize(core.size());
        for (size_t i = 0; i < core.size(); i++)
            x[i] = live(core[i]) ? v[core[i]] : V{};
        for (int u : fixed)
            x[group[u]] += v[u];
        for (size_t i = 0; i < core.size(); i++)
            x[i] /= double(width[i]);
        for (int u : fixed)
            residual[u] = v[u] - x[group[u]];
        for (size_t i = 0; i < core.size(); i++)
            if (width[i] > 1)
                residual[core[i]] = v[core[i]] - x[i];
    }
    // Internal clocks on the fixed forest commute with one another. Only
    // their integrated hazard matters. External redraws contract all residuals
    // in the group by the same factor, even as the ancestor path changes.
    void
    finish(Array &v, const Array &x)
    {
        if (site_based) {
            for (size_t i = 0; i < core.size(); i++) {
                v[core[i]] = x[i];
                if (width[i] > 1)
                    v[core[i]] += residual[core[i]] * contraction;
            }
            for (int u : fixed)
                v[u] = x[group[u]] + residual[u] * contraction;
            return;
        }
        double b = std::exp(-inside);
        for (int u : fixed)
            sub[u] = residual[u];
        for (auto it = fixed.rbegin(); it != fixed.rend(); it++) {
            int u = *it, p = par[u];
            if (core[group[p]] != p)
                sub[p] += sub[u];
        }
        for (size_t i = 0; i < core.size(); i++) {
            int u = core[i];
            v[u] = x[i];
            if (width[i] > 1) {
                sub[u] = V{};
                den[u] = survival[i];
                v[u] += residual[u] * survival[i];
            }
        }
        for (int u : fixed) {
            int p = par[u];
            double a = den[p];
            V shift = sub[p];
            if (degree[u]) {
                shift += sub[u] * (a * (1 - b) / count[u]);
                a *= b;
            }
            sub[u] = shift;
            den[u] = a;
            v[u] = x[group[u]] + shift + a * residual[u];
        }
    }
    void
    interval(Array &x, double d, bool accumulate)
    {
        if (d == 0)
            return;
        int total = 0;
        V mass = {};
        double trace = fixed_trace;
        for (size_t i = 0; i < core.size(); i++) {
            int u = core[i];
            top[i] = par[u] < 0 ? -1 : group[par[u]];
            size[i] = live(u) ? width[i] : 0;
            total += size[i];
            pool[i] = x[i] * double(width[i]);
            mass += pool[i];
        }
        // Children precede their parents, so each subtree is complete
        // when we visit it. Accumulate sizes and masses together.
        for (size_t i = 0; i < core.size(); i++) {
            if (size[i])
                trace += size[i] - 1;
            if (top[i] >= 0) {
                size[top[i]] += size[i];
                pool[top[i]] += pool[i];
            }
        }
        double h = trace ? z.l * d * total / trace : 0;
        if (accumulate)
            inside += h;
        double a = std::exp(-z.g * d), b = std::exp(-h);
        V shift = mass * ((1 - a) / total);
        for (int i = int(core.size()) - 1; i >= 0; i--) {
            if (!size[i])
                continue;
            int p = top[i];
            V change = p < 0 ? shift : pool[p];
            double stay = p < 0 ? a : clock[p];
            if (size[i] > 1) {
                change += pool[i] * (stay * (1 - b) / size[i]);
                stay *= b;
            }
            pool[i] = change;
            clock[i] = stay;
            if (accumulate)
                survival[i] *= stay;
            x[i] = x[i] * stay + change;
        }
    }

    // Departures redraw uniformly in the new tree. On the adjoint
    // pass restore the old tree and assign its departures the new mean.
    void
    boundary(int k, Array &x, bool right)
    {
        if (z.offset[k] == z.offset[k + 1])
            return;
        if (right)
            edges(k, true);
        // Only membership matters for a uniform boundary redraw.
        int total = 0;
        for (size_t i = 0; i < core.size(); i++) {
            size[i] = live(core[i]) ? width[i] : 0;
            total += size[i];
        }
        if (!total)
            throw std::invalid_argument("Empty marginal tree");
        V shift = {};
        if (right) {
            for (size_t i = 0; i < core.size(); i++)
                if (!size[i]) {
                    shift += x[i];
                    x[i] = V{};
                }
            shift /= double(total);
            for (size_t i = 0; i < core.size(); i++)
                if (size[i])
                    x[i] += shift;
        } else {
            for (size_t i = 0; i < core.size(); i++)
                shift += x[i] * double(width[i]);
            shift /= double(total);
            edges(k, false);
            for (size_t i = 0; i < core.size(); i++) {
                if (!live(core[i]))
                    x[i] = V{};
                else if (!size[i])
                    x[i] = shift;
            }
        }
    }
    // Upstream conserving redraws at the next site. Keep probability from
    // departed states pending across any intervening site-free trees.
    void
    conserving_step(Array &x, int k, bool right)
    {
        double a = 1.;
        if (z.site[k] >= 0) {
            int t = k - 1;
            while (z.site[t] < 0)
                t--;
            a = std::exp(-z.g * (z.x[k] - z.x[t]));
        }
        const size_t m = core.size();
        if (right) {
            edges(k, true);
            if (z.site[k] < 0) {
                for (size_t i = 0; i < m; i++)
                    if (!live(core[i])) {
                        pending += x[i];
                        x[i] = V{};
                    }
                return;
            }
            V all = pending, lost = pending;
            int total = 0;
            for (size_t i = 0; i < m; i++) {
                all += x[i] * double(width[i]);
                if (live(core[i]))
                    total += width[i];
                else {
                    lost += x[i];
                    x[i] = V{};
                }
            }
            V shift = ((1 - a) * all + a * lost) / double(total);
            for (size_t i = 0; i < m; i++)
                if (live(core[i]))
                    x[i] = x[i] * a + shift;
            pending = V{};
            contraction *= a;
        } else {
            if (z.site[k] >= 0) {
                V mass = {};
                int total = 0;
                for (size_t i = 0; i < m; i++)
                    if (live(core[i])) {
                        mass += x[i] * double(width[i]);
                        total += width[i];
                    }
                pending = mass / double(total);
                for (size_t i = 0; i < m; i++)
                    x[i] = x[i] * a + pending * (1 - a);
            }
            for (size_t i = 0; i < m; i++)
                if (!live(core[i]))
                    x[i] = pending;
            edges(k, false);
            for (size_t i = 0; i < m; i++)
                if (!live(core[i]))
                    x[i] = V{};
        }
    }
    struct Mix {
        int rank = 1;
        bool anchored = false;
        double w[K] = { 1 };
    };
    struct Cross {
        V a[LANES] = {};
        void
        add(V f, V b, double scale = 1.)
        {
            for (int i = 0; i < LANES; i++)
                a[i] += b * (f[i] * scale);
        }
    };
    Mix left, right;
    double *gp, *link;
    double logp = 0;
    Solver(const Events &e, double *out, double *links)
        : z(e), n(e.nodes), par(n, -1), degree(n), count(n), allele(n), group(n, -1),
          bits((size_t(n) + 63) / 64), den(n), sub(e.discrete ? 0 : n), residual(n),
          site_based(e.discrete), gp(out), link(links)
    {
    }
    int
    call(int s)
    {
        return s < 0 ? -1 : z.query[s];
    }
    std::vector<std::array<double, 2>> factors;
    // Optional greedy pair reductions at an anchor. Work on 2K oriented
    // products, each factor normalized over the active marginal donors.
    double
    reduce(Array &v, Mix &mix, int s)
    {
        int r = mix.rank, m = 2 * r;
        factors.resize(active.size() * m);
        double w[LANES] = {}, total = 0;
        for (int i = 0; i < m; i++) {
            double norm[2] = {};
            for (size_t t = 0; t < active.size(); t++) {
                int u = active[t];
                for (int h = 0; h < 2; h++) {
                    double p = v[u][2 * (i % r) + (h ^ (i / r))]
                               * (allele[u] == h ? 1 - z.mu : z.mu);
                    factors[i * active.size() + t][h] = p;
                    norm[h] += p;
                }
            }
            w[i] = mix.w[i % r] * norm[0] * norm[1];
            total += w[i];
            if (!(norm[0] > 0 && norm[1] > 0))
                throw std::runtime_error("zero factor");
            for (size_t t = 0; t < active.size(); t++)
                for (int h = 0; h < 2; h++)
                    factors[i * active.size() + t][h] /= norm[h];
        }
        if (!(total > 0))
            throw std::runtime_error("zero likelihood");
        for (int i = 0; i < m; i++)
            w[i] /= total;
        // A merge changes only one product. Cache all other pair costs
        // and move indices rather than copying the last pair of vectors.
        int slot[LANES];
        std::iota(slot, slot + m, 0);
        auto row = [&](int i) { return factors.data() + slot[i] * active.size(); };
        double costs[LANES][LANES];
        auto update = [&](int i, int j) {
            double d[2] = {};
            for (size_t t = 0; t < active.size(); t++)
                for (int h = 0; h < 2; h++)
                    d[h] += std::abs(row(i)[t][h] - row(j)[t][h]);
            // Replacing two products by their weight-averaged marginals
            // incurs an L1 error that factorizes into two distances.
            double sum = w[i] + w[j];
            double cost = sum > 0 ? w[i] * w[j] / sum * d[0] * d[1] : 0.;
            costs[slot[i]][slot[j]] = costs[slot[j]][slot[i]] = cost;
        };
        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++)
                update(i, j);
        double spent = 0;
        int forced = 0;
        while (m > 1) {
            double best = std::numeric_limits<double>::infinity();
            int a = 0, b = 1;
            for (int i = 0; i < m; i++)
                for (int j = i + 1; j < m; j++) {
                    double cost = costs[slot[i]][slot[j]];
                    if (cost < best) {
                        best = cost;
                        a = i;
                        b = j;
                    }
                }
            if (spent + best > z.tolerance) {
                if (m <= K)
                    break;
                forced++;
            }
            spent += best;
            double sum = w[a] + w[b];
            if (sum > 0)
                for (size_t t = 0; t < active.size(); t++)
                    for (int h = 0; h < 2; h++)
                        row(a)[t][h] = (row(a)[t][h] * w[a] + row(b)[t][h] * w[b]) / sum;
            w[a] = sum;
            w[b] = w[m - 1];
            slot[b] = slot[m - 1];
            m--;
            if (m <= K && spent > z.tolerance)
                break;
            for (int i = 0; i < m; i++)
                if (i != a)
                    update(i, a);
        }
        mix.rank = m;
        for (int i = 0; i < m; i++)
            mix.w[i] = w[i];
        for (size_t t = 0; t < active.size(); t++) {
            V value = {};
            for (int i = 0; i < m; i++)
                for (int h = 0; h < 2; h++)
                    value[2 * i + h] = row(i)[t][h];
            v[active[t]] = value;
        }
        size_t offset = 6 * size_t(s) + (&mix == &right ? 3 : 0);
        z.stats[offset] = m;
        z.stats[offset + 1] = spent;
        z.stats[offset + 2] = forced;
        return total;
    }
    // Observe and orient at the latest heterozygote. When full, forget
    // the oldest phase bit by averaging the two conditional marginals.
    double
    observe(Array &v, Mix &mix, int s)
    {
        int y = call(s);
        if (y < 0)
            return 1;
        decode(s);
        if (z.stats && y == 1 && mix.anchored)
            return reduce(v, mix, s);
        int r = mix.rank, branches = y == 1 && mix.anchored ? 2 : 1;
        int m = r * branches, group_size = m > K ? 2 : 1;
        V mass[2] = {};
        for (int u : active)
            mass[allele[u]] += v[u];
        double w[LANES] = {}, tot = 0;
        double scale[2][LANES][2] = {};
        Mix next{};
        next.w[0] = 0;
        next.rank = m / group_size;
        next.anchored = mix.anchored || y == 1;
        for (int i = 0; i < m; i++) {
            int t = i % r;
            w[i] = mix.w[t];
            for (int j = 0; j < 2; j++) {
                int a = (y == 2 || (y == 1 && j == 1));
                int src = 2 * t + (j ^ (i / r));
                double norm = 0;
                for (int h = 0; h < 2; h++) {
                    double e = h == a ? 1 - z.mu : z.mu;
                    scale[h][i][j] = e;
                    norm += mass[h][src] * e;
                }
                w[i] *= norm;
                for (int h = 0; h < 2; h++)
                    scale[h][i][j] /= norm;
            }
            next.w[i / group_size] += w[i];
            tot += w[i];
        }
        if (!(tot > 0))
            throw std::runtime_error("impossible genotype");
        for (int i = 0; i < m; i++)
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 2; j++)
                    if (next.w[i / group_size] > 0)
                        scale[h][i][j] *= w[i] / next.w[i / group_size];
                    else
                        scale[h][i][j] *= 1.0 / group_size;
        for (int u : active) {
            V x = v[u], out = {};
            for (int i = 0; i < m; i++)
                for (int j = 0; j < 2; j++)
                    out[2 * (i / group_size) + j]
                        += x[2 * (i % r) + (j ^ (i / r))] * scale[allele[u]][i][j];
            v[u] = out;
        }
        for (int i = 0; i < next.rank; i++)
            next.w[i] /= tot;
        double zobs = tot * (y == 1 && !mix.anchored ? 2 : 1);
        mix = next;
        return zobs;
    }
    void
    contract(int s, const Cross &all, const Cross &subset)
    {
        double mass[3] = {}, orientation[2] = {};
        for (int i = 0; i < left.rank; i++)
            for (int j = 0; j < right.rank; j++) {
                double w = left.w[i] * right.w[j];
                for (int a = 0; a < 2; a++) {
                    int u = 2 * i, v = 2 * j + a, t = 2 * j + 1 - a;
                    double x = all.a[u][v], y = all.a[u + 1][t];
                    // Residual cancellation and long tile replays can leave a
                    // few ulps outside the probability domain.
                    x = std::max(x, 0.);
                    y = std::max(y, 0.);
                    double p = std::min(x, std::max(subset.a[u][v], 0.));
                    double q = std::min(y, std::max(subset.a[u + 1][t], 0.));
                    orientation[a] += w * x * y;
                    mass[0] += w * (x - p) * (y - q);
                    mass[1] += w * (p * (y - q) + q * (x - p));
                    mass[2] += w * p * q;
                }
            }
        double total = orientation[0] + orientation[1];
        if (!(total > 0))
            throw std::runtime_error("zero posterior");
        if (call(s) == 1)
            link[s] = orientation[0] / total;
        for (int h = 0; h < 3; h++)
            gp[3 * s + h] = call(s) < 0 ? mass[h] / total : double(call(s) == h);
    }
    void
    at(int s, Array &f, Array &b)
    {
        Cross all, alt;
        if (call(s) < 0)
            decode(s);
        for (int u : active) {
            all.add(f[u], b[u]);
            if (call(s) < 0 && allele[u])
                alt.add(f[u], b[u]);
        }
        contract(s, all, alt);
    }
    void
    replay(int lo, int hi, Array &f, Array *b)
    {
        partition(lo, hi);
        contraction = 1.;
        pending = V{};
        size_t m = core.size();
        unpack(f, forward);
        if (b)
            hist.resize(m * (hi - lo));
        for (int k = lo + 1; k <= hi; k++) {
            if (site_based)
                conserving_step(forward, k, true);
            else {
                interval(forward, z.x[k] - z.x[k - 1], true);
                boundary(k, forward, true);
            }
            if (b)
                std::copy(
                    forward.begin(), forward.end(), hist.begin() + m * (k - lo - 1));
        }
        j = hi;
        list();
        finish(f, forward);
        int last = z.site[hi];
        if (!b)
            logp += std::log(observe(f, left, last));
        else {
            if (call(last) >= 0) {
                if (call(last) == 1) {
                    Mix tmp = left;
                    observe(f, left, last);
                    at(last, f, *b);
                    left = tmp;
                    // Reconstruct unobserved values for the residual correction.
                    finish(f, forward);
                } else
                    for (int h = 0; h < 3; h++)
                        gp[3 * last + h] = double(h == call(last));
                observe(*b, right, last);
            }
            unpack(*b, backward);
            // The forward/backward inner product of centred residuals is
            // invariant inside a tile. A mutation can only observe a whole
            // group. Keep one correction per pair of lanes and group.
            std::vector<Cross> corr(m);
            auto add = [&](int u) {
                int i = group[u];
                corr[i].add(f[u] - forward[i], residual[u]);
            };
            for (int u : fixed)
                add(u);
            for (size_t i = 0; i < m; i++)
                if (width[i] > 1)
                    add(core[i]);
            // The total overlap is invariant under adjoint propagation,
            // even across departures. Evaluate each pair once per tile.
            // At hidden sites only the non-ancestral groups need products.
            Cross all;
            for (size_t i = 0; i < m; i++) {
                all.add(forward[i], backward[i], double(width[i]));
                for (int h = 0; h < LANES; h++)
                    all.a[h] += corr[i].a[h];
            }
            for (int k = hi; k > lo; k--) {
                int s = z.site[k];
                if (s >= 0 && call(s) < 0) {
                    std::fill(labels.begin(), labels.end(), -1);
                    for (size_t t = z.moff[s]; t < z.moff[s + 1]; t++)
                        labels[group[z.mutation[t]]] = z.state[t];
                    Cross derived;
                    for (int i = int(m) - 1; i >= 0; i--) {
                        int p = par[core[i]];
                        if (labels[i] < 0)
                            labels[i] = p < 0 ? z.ancestral[s] : labels[group[p]];
                        if (labels[i] != z.ancestral[s]) {
                            derived.add(hist[m * (k - lo - 1) + i], backward[i],
                                double(width[i]));
                            for (int h = 0; h < LANES; h++)
                                derived.a[h] += corr[i].a[h];
                        }
                    }
                    contract(s, all, derived);
                    if (z.ancestral[s])
                        std::swap(gp[3 * s], gp[3 * s + 2]);
                }
                if (site_based)
                    conserving_step(backward, k, false);
                else {
                    boundary(k, backward, false);
                    interval(backward, z.x[k] - z.x[k - 1], false);
                }
            }
            j = lo;
            list();
            finish(*b, backward);
        }
        for (int u : fixed)
            group[u] = -1;
        for (int u : core)
            group[u] = -1;
    }
    void
    solve()
    {
        // Triangular checkpoint schedule. As each block is replayed in
        // reverse order, its successors are free for storing tile starts.
        Ids cuts{ 0 };
        for (int k = 1; k < z.events; k++)
            if ((k - cuts.back() >= z.block && (!site_based || z.site[k] >= 0))
                || call(z.site[k]) >= 0 || k == z.events - 1)
                cuts.push_back(k);
        // One forward pass creates one snapshot per block. In reverse order
        // a block can reuse every later snapshot for replay. With K slots the
        // successive blocks hold K, K-1, ..., 1 tiles, at most K(K+1)/2 total.
        int nt = int(cuts.size()) - 1, slots = 0;
        while (int64_t(slots) * (slots + 1) / 2 < nt)
            slots++;
        std::vector<Array> check(slots);
        Ids starts{ 0 };
        for (int length = slots; starts.back() < nt; length--)
            starts.push_back(
                std::min(nt, starts.back() + std::min(length, nt - starts.back())));
        Array f(n), b(n);
        move(0);
        for (int u : active)
            f[u] = V{} + 1. / active.size();
        logp = std::log(observe(f, left, 0));
        std::vector<Mix> weights(slots);
        size_t max_active = 0;
        for (int block = 0; block + 1 < int(starts.size()); block++) {
            save(f, check[block]);
            weights[block] = left;
            for (int t = starts[block]; t < starts[block + 1]; t++) {
                max_active = std::max(max_active, active.size());

                replay(cuts[t], cuts[t + 1], f, nullptr);
            }
        }
        double original_logp = logp;
        for (int block = int(starts.size()) - 2; block >= 0; block--) {
            int lo = starts[block], hi = starts[block + 1];
            move(cuts[lo]);
            auto read = [&](const Array &a) {
                for (size_t i = 0; i < active.size(); i++)
                    f[active[i]] = a[i];
            };
            read(check[block]);
            left = weights[block];
            for (int t = lo; t < hi; t++) {
                if (t > lo) {
                    auto &slot = check[block + t - lo];
                    // Avoid geometric capacity growth as marginal trees change size.
                    slot.reserve(max_active);
                    save(f, slot);
                    weights[block + t - lo] = left;
                }
                if (t + 1 < hi)
                    replay(cuts[t], cuts[t + 1], f, nullptr);
            }
            for (int t = hi - 1; t >= lo; t--) {
                if (t == nt - 1)
                    for (auto &x : b)
                        x[0] = x[1] = 1;
                move(cuts[t]);
                read(check[block + t - lo]);
                left = weights[block + t - lo];
                replay(cuts[t], cuts[t + 1], f, &b);
            }
        }
        if (!nt)
            for (int u : active)
                b[u] = V{} + 1.;
        if (nt) {
            left = weights[0];
            for (size_t i = 0; i < active.size(); i++)
                f[active[i]] = check.front()[i];
        }
        at(0, f, b);
        logp = original_logp;
    }
};

} // namespace
extern "C" int
tsls_joint(const tsls_index_t *index, const int8_t *calls, const double *bp,
    const double *hazard, size_t length, double error, double local, int conserving,
    int tile, int rank, size_t targets, double tolerance, double *stats, double *gp,
    double *link, double *logp)
{
    try {
        Events events(*index, bp, hazard, length, error, local, conserving, tile);
        events.tolerance = tolerance;
        size_t sites = index->num_sites;
        for (size_t i = 0; i < targets; i++) {
            events.stats = stats ? stats + 6 * i * sites : nullptr;
            events.query = calls + i * sites;
            for (size_t j = 0; j < sites; j++)
                if (events.query[j] < -1 || events.query[j] > 2)
                    return TSLS_ERR_BAD_PARAM_VALUE;
            if (rank == 4) {
                Solver<4> s(events, gp, link);
                s.solve();
                logp[i] = s.logp;
            } else if (rank == 2) {
                Solver<2> s(events, gp, link);
                s.solve();
                logp[i] = s.logp;
            } else
                return TSLS_ERR_BAD_PARAM_VALUE;
            gp += 3 * sites;
            link += sites;
        }
        return 0;
    } catch (const std::bad_alloc &) {
        return TSLS_ERR_NO_MEMORY;
    } catch (const std::invalid_argument &) {
        return TSLS_ERR_BAD_PARAM_VALUE;
    } catch (...) {
        return TSLS_ERR_BAD_NORMALISATION_FACTOR;
    }
}
