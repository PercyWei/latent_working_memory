// 给定每个位置的副本数，为每个头分配 K 个不同位置，使保留分数之和最大。
// 每个样本、每层独立求解。压缩残量图的节点只有 KV 头。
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
using Scores = std::array<int64_t, max_heads>;
using Counts = std::array<int, max_heads>;
using Edge = std::pair<int64_t, int>;
using Queue = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;

bool assign(const float* values, const int32_t* copies, int h, int n, int k, int64_t* out) {
    std::vector<Scores> weights(n);
    std::vector<int> owners(n);
    Counts excess{};
    excess.fill(-k);
    Queue transfer[max_heads][max_heads];
    auto holds = [&](int a, int t) { return (owners[t] >> a) & 1; };
    auto offer = [&](int a, int b, int t) {
        transfer[a][b].emplace(weights[t][a] - weights[t][b], t);
    };
    // 忽略各头配额的最优解。初始时每次转移的代价都非负。
    for (int t = 0; t < n; ++t) {
        int c = copies[t];
        if (!c) continue;
        if (c < 0 || c > h) return false;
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
    }
    // 每条弧只用仍可行的最便宜转移。代价可负，最短路用 Bellman-Ford。
    Scores price{};
    while (true) {
        Edge best[max_heads][max_heads];
        Counts parent{};
        parent.fill(-1);
        bool balanced = true;
        for (int a = 0; a < h; ++a) {
            balanced &= excess[a] == 0;
            for (int b = 0; b < h; ++b) {
                auto& q = transfer[a][b];
                while (!q.empty() && (!holds(a, q.top().second) || holds(b, q.top().second)))
                    q.pop();
                best[a][b] = q.empty() ? Edge{infinity, -1} : q.top();
            }
        }
        // 配额已满足时从每个头以 0 开始，计算最终的对偶势。
        for (int a = 0; a < h; ++a) price[a] = balanced || excess[a] > 0 ? 0 : infinity;
        for (int pass = 0; pass < h; ++pass) {
            bool changed = false;
            for (int a = 0; a < h; ++a) {
                if (price[a] == infinity) continue;
                for (int b = 0; b < h; ++b) {
                    auto [cost, t] = best[a][b];
                    if (t < 0 || price[b] <= price[a] + cost) continue;
                    price[b] = price[a] + cost;
                    parent[b] = a;
                    changed = true;
                }
            }
            if (!changed) break;
            if (pass == h - 1) return false;
        }
        if (balanced) break;
        int dest = -1;
        for (int b = 0; b < h; ++b)
            if (excess[b] < 0 && price[b] < infinity && (dest < 0 || price[b] < price[dest]))
                dest = b;
        if (dest == -1) return false;
        int b = dest;
        for (int steps = 0; parent[b] >= 0; ++steps) {
            int a = parent[b], t = best[a][b].second;
            if (steps >= h || !holds(a, t) || holds(b, t)) return false;
            owners[t] ^= (1 << a) | (1 << b);
            for (int j = 0; j < h; ++j) {
                if (!holds(j, t)) offer(b, j, t);
                else if (j != b) offer(j, a, t);
            }
            b = a;
        }
        if (excess[b] <= 0) return false;
        --excess[b];
        ++excess[dest];
    }
    // 逐位置校验最优性。加上头的对偶势之后，入选的 c 个分数必须全局最高。
    Counts used{};
    for (int t = 0; t < n; ++t) {
        if (__builtin_popcount(unsigned(owners[t])) != copies[t]) return false;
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
    }
    return std::all_of(used.begin(), used.begin() + h, [k](int m) { return m == k; });
}
}  // namespace

extern "C" int transport(const float* values, const int32_t* copies, int count, int h, int n, int k,
                         int64_t* out) {
    if (h <= 0 || h > max_heads) return -1;
    int failed = 0;
#pragma omp parallel for schedule(dynamic) reduction(+:failed)
    for (int i = 0; i < count; ++i)
        if (!assign(values + i * h * n, copies + i * n, h, n, k, out + i * h * k)) ++failed;
    return failed;
}
