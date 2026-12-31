// 固定每个位置的副本数或非零位置集合，各头选 K 个不同位置，使保留分数之和最大。
// 若只固定集合，增加一个虚拟节点，允许在每个入选位置保留 1 到 h 份。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <queue>
#include <vector>

namespace {
constexpr int max_heads = 8;
constexpr int64_t scale = int64_t{1} << 40;
constexpr int64_t infinity = int64_t{1} << 60;
constexpr int max_nodes = max_heads + 1;
using Scores = std::array<int64_t, max_nodes>;
using Counts = std::array<int, max_nodes>;
using Edge = std::pair<int64_t, int>;
using Queue = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;

bool assign(const float* values, const int32_t* copies, int h, int n, int k, int64_t* out,
            bool support) {
    const int nodes = h + int(support);
    std::vector<Scores> weights(n);
    std::vector<int> owners(n);
    Counts excess{};
    excess.fill(-k);
    excess[h] = h * k;
    Queue transfer[max_nodes][max_nodes];
    auto holds = [&](int a, int t) { return (owners[t] >> a) & 1; };
    auto size = [&](int t) { return __builtin_popcount(unsigned(owners[t])); };
    auto valid = [&](int a, int b, int t) {
        if (a == h) return b < h && !holds(b, t);
        if (b == h) return holds(a, t) && size(t) > 1;
        return holds(a, t) && !holds(b, t);
    };
    auto offer = [&](int a, int b, int t) {
        transfer[a][b].emplace(weights[t][a] - weights[t][b], t);
    };
    // 每个位置先取指定份数或只取一份。虚拟节点在初始图中没有入边。
    for (int t = 0; t < n; ++t) {
        int c = copies[t];
        if (!c) continue;
        if (c < 0 || c > h) return false;
        if (support) c = 1;
        excess[h] -= c;
        Counts order{};
        std::iota(order.begin(), order.begin() + h, 0);
        auto& w = weights[t];
        for (int a = 0; a < h; ++a)
            w[a] = std::llround(double(values[a * n + t]) * scale);
        std::sort(order.begin(), order.begin() + h, [&](int a, int b) {
            return w[a] == w[b] ? a < b : w[a] > w[b];
        });
        for (int i = 0; i < c; ++i) {
            owners[t] |= 1 << order[i];
            ++excess[order[i]];
            for (int j = c; j < h; ++j) offer(order[i], order[j], t);
        }
        if (support)
            for (int i = c; i < h; ++i) offer(h, order[i], t);
    }
    // 每条弧只用仍可行的最便宜转移。代价可负，最短路用 Bellman-Ford。
    Scores price{};
    while (true) {
        Edge best[max_nodes][max_nodes];
        Counts parent{};
        parent.fill(-1);
        bool balanced = true;
        for (int a = 0; a < nodes; ++a) {
            balanced &= excess[a] == 0;
            for (int b = 0; b < nodes; ++b) {
                auto& q = transfer[a][b];
                while (!q.empty() && !valid(a, b, q.top().second))
                    q.pop();
                best[a][b] = q.empty() ? Edge{infinity, -1} : q.top();
            }
        }
        // 配额已满足时从每个头以 0 开始，计算最终的对偶势。
        for (int a = 0; a < nodes; ++a) price[a] = balanced || excess[a] > 0 ? 0 : infinity;
        for (int pass = 0; pass < nodes; ++pass) {
            bool changed = false;
            for (int a = 0; a < nodes; ++a) {
                if (price[a] == infinity) continue;
                for (int b = 0; b < nodes; ++b) {
                    auto [cost, t] = best[a][b];
                    if (t < 0 || price[b] <= price[a] + cost) continue;
                    price[b] = price[a] + cost;
                    parent[b] = a;
                    changed = true;
                }
            }
            if (!changed) break;
            if (pass == nodes - 1) return false;
        }
        if (balanced) break;
        int dest = -1;
        for (int b = 0; b < nodes; ++b)
            if (excess[b] < 0 && price[b] < infinity && (dest < 0 || price[b] < price[dest]))
                dest = b;
        if (dest == -1) return false;
        int b = dest;
        for (int steps = 0; parent[b] >= 0; ++steps) {
            int a = parent[b], t = best[a][b].second;
            if (steps >= nodes || !valid(a,b,t)) return false;
            if (a < h) owners[t] ^= (1 << a);
            if (b < h) owners[t] ^= (1 << b);
            for (int j = 0; j < nodes; ++j) {
                if (valid(b, j, t)) offer(b, j, t);
                if (valid(j, a, t)) offer(j, a, t);
            }
            if (support && a == h && size(t) == 2)
                for (int j = 0; j < h; ++j)
                    if (j != b && holds(j, t)) offer(j, h, t);
            b = a;
        }
        if (excess[b] <= 0) return false;
        --excess[b];
        ++excess[dest];
    }
    // 逐位置校验最优性。加上头的对偶势之后，入选的 c 个分数必须全局最高。
    Counts used{};
    for (int t = 0; t < n; ++t) {
        if (support ? (size(t) != 0) != (copies[t] != 0) : size(t) != copies[t]) return false;
        int64_t lowest = infinity, highest = -infinity;
        for (int a = 0; a < h; ++a) {
            int64_t score = weights[t][a] + price[a];
            if (holds(a, t)) {
                if (used[a] >= k) return false;
                out[a * k + used[a]++] = t;
                lowest = std::min(lowest, score);
            } else {
                highest = std::max(highest, score);
            }
        }
        if (lowest < highest) return false;
        if (support && size(t)) {
            if (size(t) > 1 && lowest < price[h]) return false;
            if (highest > price[h]) return false;
        }
    }
    return std::all_of(used.begin(), used.begin() + h, [k](int m) { return m == k; });
}
}  // namespace

extern "C" int assign_positions(const float* values, const int32_t* copies, int count, int h, int n,
                                int k, int64_t* out, int support) {
    if (h <= 0 || h > max_heads) return -1;
    int failed = 0;
#pragma omp parallel for schedule(dynamic) reduction(+:failed)
    for (int i = 0; i < count; ++i)
        if (!assign(values + i * h * n, copies + i * n, h, n, k, out + i * h * k, support)) ++failed;
    return failed;
}
