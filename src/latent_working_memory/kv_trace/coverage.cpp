// 从自由选取开始，每一步额外保住一个原位置。只有建库时存下的边可以参与。
// 在源点、各 KV 头和终点之间压缩残量图，位置作为弧的见证。代价按 2^-40 量化。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

namespace {
constexpr int max_heads = 8;
constexpr int nodes = max_heads + 2;
constexpr int64_t unit = int64_t{1} << 40;
constexpr int64_t inf = int64_t{1} << 60;
using Edge = std::pair<int64_t, int>;
using Heap = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;
using Costs = std::array<int64_t, nodes>;

struct Position {
    Costs w;
    int owner = 0;
    bool prior = false;
    Position() { w.fill(-1); }
    bool selected(int h) const { return owner & (1 << h); }
    bool available(int h) const { return w[h] >= 0 && !selected(h); }
    bool can_drop() const { return !prior || (owner & (owner - 1)); }
};

bool frontier(const float* weight, const int32_t* pos, const uint8_t* prior,
              const int64_t* top, int h, int k, const int32_t* percent,
              int levels, int64_t* out) {
    const int start = h, end = h + 1, m = 2 * k;
    std::vector<Position> sites(1 + *std::max_element(pos, pos + h * m));
    for (int a = 0; a < h; ++a) {
        for (int j = a * m; j < (a + 1) * m; ++j) {
            auto& t = sites[pos[j]];
            if (t.w[a] >= 0 || !(weight[j] >= 0 && weight[j] <= 1)) return false;
            t.w[a] = std::llround(weight[j] * double(unit));
            t.prior |= prior[j];
        }
        for (int j = a * k; j < (a + 1) * k; ++j)
            sites[pos[a * m + top[j]]].owner |= 1 << a;
    }
    int support = 0, missed = 0;
    Heap arcs[nodes][nodes];
    auto update = [&](int j) {
        const auto& t = sites[j];
        if (t.prior && !t.owner) {
            for (int b = 0; b < h; ++b)
                if (t.available(b)) arcs[start][b].emplace(-t.w[b], j);
        }
        for (int a = 0; a < h; ++a) if (t.selected(a)) {
            if (t.can_drop()) arcs[a][end].emplace(t.w[a], j);
            for (int b = 0; b < h; ++b)
                if (t.available(b)) arcs[a][b].emplace(t.w[a] - t.w[b], j);
        }
    };
    for (int j = 0; j < int(sites.size()); ++j) {
        support += sites[j].prior;
        missed += sites[j].prior && !sites[j].owner;
        update(j);
    }
    auto valid = [&](int a, int b, int j) {
        const auto& t = sites[j];
        if (a == start) return t.prior && !t.owner && t.available(b);
        if (b == end) return t.selected(a) && t.can_drop();
        return t.selected(a) && t.available(b);
    };

    // 不依赖优先队列。对完整的压缩残量图查负环，给每个报告的解作最优性核验。
    auto certified = [&]() {
        Costs cost[nodes];
        for (auto& row : cost) row.fill(inf);
        int covered = 0;
        auto add = [&](int a, int b, int64_t w) { cost[a][b] = std::min(cost[a][b], w); };
        for (const auto& t : sites) {
            const bool used = t.prior && t.owner;
            covered += used;
            for (int a = 0; a < h; ++a) {
                if (t.available(a)) {
                    add(end, a, -t.w[a]);
                    if (t.prior && !used) add(start, a, -t.w[a]);
                }
                if (!t.selected(a)) continue;
                if (used) add(a, start, t.w[a]);
                if (t.can_drop()) add(a, end, t.w[a]);
                for (int b = 0; b < h; ++b)
                    if (t.available(b)) add(a, b, t.w[a] - t.w[b]);
            }
        }
        if (covered + missed != support) return false;
        // 所有旧位置保护数的下界可松弛到更高的实际覆盖。保留自由供给到保护供给的残量边。
        add(end, start, 0);
        Costs d{};
        for (int it = 0; it < h + 2; ++it) {
            bool change = false;
            for (int a = 0; a <= end; ++a)
                for (int b = 0; b <= end; ++b)
                    if (d[a] + cost[a][b] < d[b]) {
                        d[b] = d[a] + cost[a][b];
                        change = true;
                    }
            if (!change) return true;
        }
        return false;
    };

    int64_t last = 0;
    for (int level = 0; level < levels; ++level) {
        const int allowed = support * percent[level] / 100;
        while (missed > allowed) {
            Edge best[nodes][nodes];
            for (int a = 0; a <= start; ++a)
                for (int b = 0; b <= end; ++b) {
                    auto& q = arcs[a][b];
                    while (!q.empty() && !valid(a, b, q.top().second)) q.pop();
                    best[a][b] = q.empty() ? Edge{inf, -1} : q.top();
                }
            Costs d;
            d.fill(inf);
            d[start] = 0;
            std::array<int, nodes> parent;
            parent.fill(-1);
            for (int it = 0; it < h + 2; ++it) {
                bool changed = false;
                for (int a = 0; a <= start; ++a) if (d[a] < inf) {
                    for (int b = 0; b <= end; ++b) {
                        auto [cost, j] = best[a][b];
                        if (j < 0 || d[a] + cost >= d[b]) continue;
                        d[b] = d[a] + cost;
                        parent[b] = a;
                        changed = true;
                    }
                }
                if (!changed) break;
                if (it == h + 1) return false;
            }
            if (d[end] == inf || d[end] < last) return false;
            last = d[end];
            int b = end;
            for (int step = 0; b != start; ++step) {
                const int a = parent[b];
                if (a < 0 || step > h) return false;
                const int j = best[a][b].second;
                if (!valid(a, b, j)) return false;
                if (a != start) sites[j].owner ^= 1 << a;
                if (b != end) sites[j].owner ^= 1 << b;
                update(j);
                b = a;
            }
            --missed;
        }
        if (!certified()) return false;
        for (int a = 0; a < h; ++a) {
            int count = 0;
            for (int j = 0; j < m; ++j) if (sites[pos[a*m+j]].selected(a)) {
                if (count >= k) return false;
                out[(level*h+a)*k+count++] = j;
            }
            if (count != k) return false;
        }
    }
    return missed == 0;
}
}  // namespace

extern "C" int coverage_path(const float* weight, const int32_t* pos, const uint8_t* prior,
                             const int64_t* top, int count, int h, int k, const int32_t* percent,
                             int levels, int64_t* out) {
    if (h <= 0 || h > max_heads) return -1;
    int failed = 0;
    const int row = h * k;
#pragma omp parallel for schedule(dynamic) reduction(+:failed)
    for (int i = 0; i < count; ++i)
        if (!frontier(weight + i*2*row, pos + i*2*row, prior + i*2*row,
                      top + i*row, h, k, percent, levels, out + i*levels*row))
            ++failed;
    return failed;
}
