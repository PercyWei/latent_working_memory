// 已知两道问题。在各头读数相同的条件下，求每种文档投影并集预算的最优得分。
// 类别采用两位掩码。0 未用，1 仅供第一题，2 仅供第二题，3 共享。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace {
using Edge = std::pair<double, int>;
using Scores = std::array<double, 4>;
constexpr double eps = 1e-13;
constexpr double neg = -std::numeric_limits<double>::infinity();

struct Move {
    int item, to;
};

struct Head {
    std::vector<int> positions;
    std::vector<int> shared;
    std::vector<Move> moves;
    std::vector<double> gain;
    std::vector<int> end{0};

    // 从公共清单重放最优增广。掩码中所有选择都在原文坐标下返回。
    bool emit(int k, int depth, int64_t *out) const {
        std::vector<int> owner(positions.size());
        for (int t : shared)
            owner[t] = 3;
        for (int i = 0; i < end[depth]; ++i)
            owner[moves[i].item] = moves[i].to;
        int a = 0, b = 0, common = 0;
        for (int t = 0; t < int(owner.size()); ++t) {
            if (owner[t] & 1) {
                if (a >= k) return false;
                out[a++] = positions[t];
            }
            if (owner[t] & 2) {
                if (b >= k) return false;
                out[k + b++] = positions[t];
            }
            common += owner[t] == 3;
        }
        return a == k && b == k && common == k - depth;
    }
};

struct Residual {
    std::vector<Scores> score;
    std::vector<int> owner;
    std::priority_queue<Edge> heap[4][4];
    Edge best[4][4];

    void put(int t, int src) {
        owner[t] = src;
        for (int dest = 0; dest < 4; ++dest)
            if (src != dest)
                heap[src][dest].push({score[t][dest] - score[t][src], t});
    }

    // 同类的条目可以互换，弧上只需保留当前收益最大的一个。
    // 检查当前定额下的残量图没有正收益环。
    bool update() {
        double d[4][4]{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                if (i == j) continue;
                auto &h = heap[i][j];
                while (!h.empty() && owner[h.top().second] != i) h.pop();
                best[i][j] = h.empty() ? Edge{neg, -1} : h.top();
                d[i][j] = best[i][j].first;
            }
        for (int h = 0; h < 4; ++h)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    d[i][j] = std::max(d[i][j], d[i][h] + d[h][j]);
        for (int h = 0; h < 4; ++h)
            if (d[h][h] > eps) return false;
        return true;
    }

    // 只需考察两端固定的五条简单路。各条弧出自不同类别，所以用到不同条目。
    double augment(int src, int dest, Head &h) {
        int between[2], n = 0;
        for (int i = 0; i < 4; ++i)
            if (i != src && i != dest) between[n++] = i;
        int path[4]{src, dest}, length = 1;
        double value = best[src][dest].first;
        for (int j = 0; j < 2; ++j) {
            int a = between[j], b = between[1-j];
            double q = best[src][a].first + best[a][dest].first;
            if (q > value) {
                value = q;
                path[1] = a; path[2] = dest; length = 2;
            }
            q = best[src][a].first + best[a][b].first + best[b][dest].first;
            if (q > value) {
                value = q;
                path[1] = a; path[2] = b; path[3] = dest; length = 3;
            }
        }
        if (!std::isfinite(value)) return neg;
        for (int j = 0; j < length; ++j) {
            int u = path[j], v = path[j+1];
            int t = best[u][v].second;
            h.moves.push_back({t,v});
            put(t, v);
        }
        return value;
    }
};

// 每类的名额至多用到 2k 个不同位置。三种权重各自的前 2k 的并集
// 一定包含一个最优解。输入三段按 a+b、a、b 的顺序从大到小排列。
bool frontier(int n, int p, int k, const int64_t *id, const double *a,
              const double *b, Head &h) {
    Residual r;
    std::vector<char> seen(n);
    double base = 0, native = 0;
    for (int t = 0; t < 3*p; ++t) {
        if (id[t] < 0 || id[t] >= n) return false;
        if (t < k) {
            base += a[t] + b[t];
            native += a[p+t] + b[2*p+t];
        }
        if (seen[id[t]]) continue;
        seen[id[t]] = 1;
        int j = int(h.positions.size());
        h.positions.push_back(int(id[t]));
        r.score.push_back({0, a[t], b[t], a[t]+b[t]});
        r.owner.push_back(0);
        if (t < k) h.shared.push_back(j);
        r.put(j, t < k ? 3 : 0);
    }
    if (int(h.shared.size()) != k || !r.update()) return false;
    double value = base;
    for (int d = 1; d <= p-k; ++d) {
        // 并集多一份。共享和未用各少一个，两种单题所有权各多一个。
        double g = r.augment(3, 1, h);
        if (!r.update()) return false;
        g += r.augment(0, 2, h);
        if (!std::isfinite(g) || !r.update()) return false;
        if (!h.gain.empty() && g > h.gain.back() + eps) return false;
        if (g <= 0) break;
        h.gain.push_back(g);
        h.end.push_back(int(h.moves.size()));
        value += g;
    }
    return std::abs(native - value) < eps;
}
} // namespace

// 两档额外存储，每档先均分再全局分配。pair 的输出形状为 [4, m, 2, k]。
extern "C" int joint_storage(int m, int n, int k, const int *caps, const int64_t *id,
                             const double *a, const double *b, int64_t *pair,
                             double *gain, double *price) {
    if (m <= 0 || n < k || k <= 0 || caps[0] < 0 || caps[0] >= caps[1] || caps[1] > k)
        return -1;
    int p = std::min(n, 2*k);
    std::vector<Head> heads(m);
    std::vector<int> used(m);
    std::priority_queue<Edge> next;
    for (int i = 0; i < m; ++i) {
        int offset = i*3*p;
        auto &h = heads[i];
        if (!frontier(n, p, k, id+offset, a+offset, b+offset, h)) return -2;
        if (!h.gain.empty()) next.push({h.gain[0], i});
    }
    int allocated = 0;
    for (int j = 0; j < 2; ++j) {
        while (!next.empty() && allocated < m*caps[j]) {
            int i = next.top().second;
            next.pop();
            ++allocated;
            int depth = ++used[i];
            if (depth < int(heads[i].gain.size()))
                next.push({heads[i].gain[depth], i});
        }
        price[j] = next.empty() ? 0 : next.top().first;
        for (int i = 0; i < m; ++i) {
            auto &h = heads[i];
            // 任何已取边际都不低于最大的未取边际。
            if (used[i] && h.gain[used[i]-1]+eps < price[j]) return -3;
            for (int global = 0; global < 2; ++global) {
                int count = global ? used[i] : std::min(caps[j], int(h.gain.size()));
                int row = (2*j+global)*m + i;
                if (!h.emit(k, count, pair+row*2*k)) return -4;
                double sum = 0;
                for (int t = 0; t < count; ++t) sum += h.gain[t];
                gain[row] = sum;
            }
        }
    }
    return 0;
}
