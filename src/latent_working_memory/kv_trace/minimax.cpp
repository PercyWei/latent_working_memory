// 固定每个位置的副本数与每头配额。先最小化最坏排名亏空，再最大化排名分数总和。
// 传入的原始分配已在固定列和下最大化排名总分。每次候选上界都从该最优分配开始。
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace {
constexpr int max_heads = 8, max_nodes = 3 * max_heads, inf = 1 << 28;
using Heads = std::array<int, max_heads>;
using Nodes = std::array<int, max_nodes>;
using Edge = std::pair<int, int>;
using Heap = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;

struct Column {
    int t, copies, owners;
    Heads score, group;
    bool holds(int h) const { return (owners >> h) & 1; }
};

int deficit(const std::vector<Column> &cols, int h, const Heads &high) {
    Heads missed = high, below{};
    for (const auto &col : cols)
        for (int i = 0; i < h; ++i)
            if (col.holds(i)) {
                const int type = col.group[i] % 3;
                missed[i] -= type == 0;
                below[i] += type == 2;
            }
    int d = 0;
    for (int i = 0; i < h; ++i)
        d = std::max({d, missed[i], below[i]});
    return d;
}

// 每头按高于、等于、低于第 k 名分三组。高组能向下一组输送余量，反向只能收回已输送的流。
// 对每个候选上界，返回 1 表示最优可行解，0 表示有割证明不可行，-1 表示验证失败。
int bounded(std::vector<Column> &cols, int h, int k, const Heads &high, int r) {
    const int n = 3 * h;
    Nodes demand{}, extra{}, flow{};
    Heap edges[max_nodes][max_nodes];
    auto offer = [&](int a, int b, int j) {
        const auto &c = cols[j];
        if (c.holds(a) && !c.holds(b))
            edges[c.group[a]][c.group[b]].emplace(c.score[a] - c.score[b], j);
    };
    for (int j = 0; j < int(cols.size()); ++j) {
        const auto &c = cols[j];
        for (int a = 0; a < h; ++a)
            if (c.holds(a)) {
                ++extra[c.group[a]];
                for (int b = 0; b < h; ++b)
                    offer(a, b, j);
            }
    }
    for (int i = 0; i < h; ++i) {
        int g = 3 * i;
        demand[g] = std::max(0, high[i] - r);
        demand[g + 1] = k - r - demand[g];
        demand[g + 2] = r;
        for (int a = g; a < g + 3; ++a) {
            extra[a] -= demand[a];
            if (a < g + 2 && extra[a] > 0) {
                flow[a] = extra[a];
                extra[a + 1] += flow[a];
                extra[a] = 0;
            }
        }
    }
    for (;;) {
        Edge best[max_nodes][max_nodes];
        Nodes dist, parent;
        parent.fill(-1);
        bool balanced = true;
        for (int a = 0; a < n; ++a) {
            balanced &= extra[a] == 0;
            for (int b = 0; b < n; ++b) {
                auto &q = edges[a][b];
                while (!q.empty()) {
                    const auto &c = cols[q.top().second];
                    if (c.holds(a / 3) && !c.holds(b / 3))
                        break;
                    q.pop();
                }
                best[a][b] = q.empty() ? Edge{inf, -1} : q.top();
            }
            // 本行建好后再写出边，避免下一行初始化时覆盖反向边。
            if (a % 3 < 2)
                best[a][a + 1] = {0, -2};
            if (a % 3 > 0 && flow[a - 1])
                best[a][a - 1] = {0, -2};
        }
        // 保持无负环。平衡后从所有组出发，核对全部转移和组内边的约化费用。
        for (int a = 0; a < n; ++a)
            dist[a] = balanced || extra[a] > 0 ? 0 : inf;
        for (int pass = 0; pass < n; ++pass) {
            bool changed = false;
            for (int a = 0; a < n; ++a) {
                if (dist[a] == inf)
                    continue;
                for (int b = 0; b < n; ++b) {
                    const int w = best[a][b].first;
                    if (w != inf && dist[b] > dist[a] + w) {
                        dist[b] = dist[a] + w;
                        parent[b] = a;
                        changed = true;
                    }
                }
            }
            if (!changed)
                break;
            if (pass == n - 1)
                return -1;
        }
        if (balanced) {
            Nodes check{};
            for (const auto &c : cols) {
                if (__builtin_popcount(unsigned(c.owners)) != c.copies)
                    return -1;
                int low = inf, top = -inf;
                for (int i = 0; i < h; ++i) {
                    const int a = c.group[i], adjusted = c.score[i] + dist[a];
                    if (c.holds(i)) {
                        low = std::min(low, adjusted);
                        ++check[a];
                    } else
                        top = std::max(top, adjusted);
                }
                if (low < top)
                    return -1;
            }
            for (int a = 0; a < n; ++a) {
                if (a % 3 < 2) {
                    if (dist[a] < dist[a + 1] || (flow[a] && dist[a] != dist[a + 1]))
                        return -1;
                    check[a] -= flow[a];
                    check[a + 1] += flow[a];
                }
                if (check[a] != demand[a])
                    return -1;
            }
            return 1;
        }
        int dest = -1;
        for (int b = 0; b < n; ++b)
            if (extra[b] < 0 && dist[b] < inf && (dest < 0 || dist[b] < dist[dest]))
                dest = b;
        if (dest == -1) {
            // 不可达组必然构成各头的前缀。其需求必须严格超过这些前缀能共同获得的副本数。
            int need = 0, capacity = 0;
            for (int a = 0; a < n; ++a) {
                if (a % 3 < 2 && dist[a] < inf && dist[a + 1] == inf)
                    return -1;
                if (dist[a] == inf)
                    need += demand[a];
            }
            for (const auto &c : cols) {
                int count = 0;
                for (int i = 0; i < h; ++i)
                    count += dist[c.group[i]] == inf;
                capacity += std::min(c.copies, count);
            }
            return need > capacity ? 0 : -1;
        }
        int b = dest;
        for (int steps = 0; parent[b] >= 0; ++steps) {
            int a = parent[b], j = best[a][b].second;
            if (steps >= n)
                return -1;
            if (j == -2) {
                if (a < b)
                    ++flow[a];
                else if (--flow[b] < 0)
                    return -1;
            } else {
                auto &c = cols[j];
                if (!c.holds(a / 3) || c.holds(b / 3))
                    return -1;
                c.owners ^= (1 << (a / 3)) | (1 << (b / 3));
                for (int i = 0; i < h; ++i) {
                    offer(b / 3, i, j);
                    offer(i, a / 3, j);
                }
            }
            b = a;
        }
        if (extra[b] <= 0)
            return -1;
        --extra[b];
        ++extra[dest];
    }
}

bool solve(const float *score, int h, int n, int budget, const int64_t *input, int64_t *out,
           int32_t &radius) {
    std::vector<int> owners(n);
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < budget; ++j)
            owners[input[i * budget + j]] |= 1 << i;
    std::vector<Column> cols;
    cols.reserve(h * budget);
    int k = budget;
    for (int t = 0; t < n; ++t) {
        if (!owners[t])
            continue;
        int count = __builtin_popcount(unsigned(owners[t]));
        if (count == h) {
            --k;
            continue;
        }
        Column c{t, count, owners[t], {}, {}};
        for (int i = 0; i < h; ++i)
            c.score[i] = int(score[i * n + t]);
        cols.push_back(c);
    }
    Heads high{};
    if (k) {
        std::vector<int> order(cols.size());
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < int(cols.size()); ++j)
                order[j] = cols[j].score[i];
            std::nth_element(order.begin(), order.begin() + k - 1, order.end(),
                             std::greater<int>());
            int threshold = order[k - 1];
            for (auto &c : cols) {
                c.group[i] = 3 * i + 1 + (c.score[i] < threshold) - (c.score[i] > threshold);
                high[i] += c.score[i] > threshold;
            }
        }
    }
    int lo = 0, hi = deficit(cols, h, high);
    while (lo < hi) {
        int r = (lo + hi) / 2;
        auto attempt = cols;
        int status = bounded(attempt, h, k, high, r);
        if (status < 0)
            return false;
        if (status == 0)
            lo = r + 1;
        else {
            hi = deficit(attempt, h, high);
            if (hi > r || hi < lo)
                return false;
            for (const auto &c : attempt)
                owners[c.t] = c.owners;
        }
    }
    radius = hi;
    Heads used{};
    for (int t = 0; t < n; ++t)
        if (owners[t])
            for (int i = 0; i < h; ++i)
                if ((owners[t] >> i) & 1) {
                    if (used[i] >= budget)
                        return false;
                    out[i * budget + used[i]++] = t;
                }
    return std::all_of(used.begin(), used.begin() + h, [budget](int x) { return x == budget; });
}
} // namespace

extern "C" int minimax_positions(const float *scores, int count, int h, int n, int k,
                                 const int64_t *ranked, int64_t *out, int32_t *radius) {
    if (h <= 0 || h > max_heads)
        return -1;
    int failed = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : failed)
    for (int i = 0; i < count; ++i)
        if (!solve(scores + i * h * n, h, n, k, ranked + i * h * k, out + i * h * k, radius[i]))
            ++failed;
    return failed;
}
