#include "internal.h"

namespace remi_uv {
// Two UV edges that leave one point along nearly the same ray can
// cross after the atlas is rounded to float. Catch these narrow slits
// before packing, ignoring genuinely shared edges.
static bool narrow(const Corners &a, const Corners &b, double guard) {
    int i = -1, j = -1;
    for (int u = 0; u < 3; ++u)
        for (int v = 0; v < 3; ++v)
            if (a[u].x == b[v].x && a[u].y == b[v].y) {
                if (i != -1)
                    return false;
                i = u;
                j = v;
            }
    if (i < 0)
        return false;
    for (int u = 1; u <= 2; ++u)
        for (int v = 1; v <= 2; ++v) {
            auto x = a[(i + u) % 3] - a[i], y = b[(j + v) % 3] - b[j];
            if (dot(x, y) > 0. && std::abs(cross(x, y)) < guard * std::max(norm(x), norm(y)))
                return true;
        }
    return false;
}

bool intersecting(const std::vector<Corners> &uv, std::vector<Edge> &pairs, Id limit, double guard) {
    std::vector<Bounds> boxes(uv.size());
    for (Id i = 0; i < uv.size(); ++i)
        for (auto p : uv[i])
            boxes[i].add(p);
    Tree tree(boxes);
    for (Id i = 0; i < boxes.size(); ++i) {
        if (!tree.query(
                boxes[i], [] { return 0.; },
                [&](int j) {
                    if (Id(j) <= i || (!overlap(uv[i], uv[j]) && !(guard > 0 && narrow(uv[i], uv[j], guard))))
                        return true;
                    pairs.push_back({i, Id(j)});
                    return pairs.size() < limit;
                }))
            break;
    }
    return !pairs.empty();
}

double distortion(const Mesh &m, Id f, const Corners &uv) {
    auto [a, b, c] = m.triangles[f];
    auto e = m.positions[b] - m.positions[a], v = m.positions[c] - m.positions[a];
    double len = norm(e), area = norm(cross(e, v));
    if (!(len > 0 && area > 0))
        return INFINITY;
    Point du = (uv[1] - uv[0]) * (1. / len);
    Point dv = (uv[2] - uv[0] - du * (dot(e, v) / len)) * (len / area);
    // sigma_max / sigma_min, recovering the small value from the determinant.
    double x = dot(du, du), y = dot(dv, dv), z = dot(du, dv);
    double det = std::abs(cross(du, dv));
    return det > 0 ? (x + y + std::hypot(x - y, 2 * z)) / (2 * det) : INFINITY;
}

struct Union {
    std::vector<Id> parent;
    explicit Union(Id n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    Id root(Id i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    void merge(Id a, Id b) {
        a = root(a);
        b = root(b);
        if (a != b)
            parent[std::max(a, b)] = std::min(a, b);
    }
};

static double gap_between(const std::vector<Side> &boundary, const Atlas &atlas) {
    if (boundary.empty())
        return INFINITY;
    auto ends = [&](size_t i) {
        auto s = boundary[i];
        const auto &t = atlas.uvs[s.t];
        return std::pair{t[s.k], t[(s.k + 1) % 3]};
    };
    std::vector<Bounds> boxes(boundary.size());
    for (size_t i = 0; i < boundary.size(); ++i) {
        auto [a, b] = ends(i);
        boxes[i].add(a);
        boxes[i].add(b);
    }
    Tree tree(boxes);
    double best = INFINITY;
    for (size_t i = 0; i < boundary.size(); ++i) {
        auto seg = ends(i);
        tree.query(
            boxes[i], [&] { return best; },
            [&](int j) {
                if (size_t(j) <= i || atlas.chart_ids[boundary[i].t] == atlas.chart_ids[boundary[j].t])
                    return true;
                auto [c, d] = ends(j);
                auto [p, q] = closest_pair(seg.first, seg.second, c, d);
                best = std::min(best, dot(p - q, p - q));
                return best > 0;
            });
        if (best == 0)
            break;
    }
    return std::sqrt(best);
}

static double quantile(const std::vector<double> &sorted, double p) {
    double rank = p * (sorted.size() - 1);
    auto i = size_t(rank);
    return sorted[i] + (rank - i) * (sorted[std::min(i + 1, sorted.size() - 1)] - sorted[i]);
}

Stats measure(const Topology &topo, Atlas &atlas, int resolution, double gap, Id limit) {
    const auto &m = topo.m;
    auto &uv = atlas.uvs;
    Id n = Id(m.triangles.size());
    if (uv.size() != n || resolution <= 0 || !(gap >= 0.) || limit > 1000000)
        throw std::invalid_argument("Invalid UV arrays or validation options");
    Stats s;
    s.triangles = n;
    Union merge(n);
    std::vector<Side> boundary;
    size_t creases = 0;
    for (auto side : topo.sides) {
        auto [key, i, k] = side;
        auto half = topo.twin[3 * i + k];
        if (half != none) {
            Id j = half / 3, b = half % 3;
            if (dot(topo.normals[i], topo.normals[j]) < 0.7)
                ++creases;
            if (norm(uv[i][k] - uv[j][(b + 1) % 3]) < 1e-8 && norm(uv[i][(k + 1) % 3] - uv[j][b]) < 1e-8) {
                merge.merge(i, j);
                continue;
            }
        }
        boundary.push_back(side);
        if (atlas.seams.empty() || atlas.seams.back() != key)
            atlas.seams.push_back(key);
    }
    atlas.classification = topo.irregular ? "IRREGULAR" : creases > n / 3 ? "HARD_SURFACE" : "ORGANIC";
    std::vector<Id> ids(n, none);
    atlas.chart_ids.resize(n);
    for (Id i = 0; i < n; ++i) {
        Id r = merge.root(i);
        if (ids[r] == none)
            ids[r] = s.charts++;
        atlas.chart_ids[i] = ids[r];
    }
    if (s.charts == 1 && boundary.size() >= 3 && !topo.irregular)
        atlas.classification = "OPEN_SURFACE";
    std::vector<double> signed_sum(s.charts), signs(n), ratios;
    std::vector<std::pair<double, double>> density;
    Bounds bounds;
    double area = 0;
    for (Id i = 0; i < n; ++i) {
        bool finite = true;
        for (auto p : uv[i]) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
                finite = false;
                ++s.nonfinite;
            } else
                bounds.add(p);
        }
        if (!finite)
            continue;
        if (topo.area[i] == 0) {
            ++s.degenerate;
            continue;
        }
        double a = 0.5 * cross(uv[i][1] - uv[i][0], uv[i][2] - uv[i][0]);
        double d = distortion(m, i, uv[i]);
        if (std::abs(a) <= 1e-16 || !std::isfinite(d)) {
            ++s.collapsed;
            continue;
        }
        signed_sum[atlas.chart_ids[i]] += a;
        signs[i] = a;
        area += topo.area[i];
        s.occupancy += std::abs(a);
        density.emplace_back(std::abs(a) / topo.area[i], topo.area[i]);
        ratios.push_back(d);
    }
    for (Id i = 0; i < n; ++i) {
        if ((signed_sum[atlas.chart_ids[i]] < 0 ? -1 : 1) * signs[i] < 0) {
            ++s.flipped;
            s.flipped_faces.push_back(polygon(m, i));
        }
    }
    std::sort(s.flipped_faces.begin(), s.flipped_faces.end());
    s.flipped_faces.erase(std::unique(s.flipped_faces.begin(), s.flipped_faces.end()), s.flipped_faces.end());
    if (!ratios.empty()) {
        std::sort(ratios.begin(), ratios.end());
        s.median = quantile(ratios, 0.5);
        s.p95 = quantile(ratios, 0.95);
        s.worst = ratios.back();
        std::sort(density.begin(), density.end());
        double weight = 0;
        size_t k = 0;
        for (auto [r, w] : density) {
            weight += w;
            while (k < 3 && weight >= (0.05 + 0.45 * k) * area)
                s.density[k++] = std::sqrt(r * area / s.occupancy);
        }
        s.bounds = {bounds.low.x, bounds.low.y, bounds.high.x, bounds.high.y};
    }
    if (s.nonfinite || s.collapsed || ratios.empty())
        return s;
    s.checked = true;
    intersecting(uv, s.overlaps, limit + 1);
    if (s.overlaps.size() > limit) {
        s.complete = false;
        s.overlaps.resize(limit);
    }
    if (!s.overlaps.empty() || !s.complete)
        return s;
    if (s.charts > 1)
        s.minimum_gap = gap_between(boundary, atlas) * resolution;
    s.gap_valid = s.charts == 1 || s.minimum_gap + 1e-3 >= gap;
    s.valid = s.gap_valid && !s.flipped && bounds.low.x >= -1e-7 && bounds.low.y >= -1e-7 &&
              bounds.high.x <= 1.0000001 && bounds.high.y <= 1.0000001;
    return s;
}

Atlas validate(const Mesh &m, const std::vector<Corners> &uv, int resolution, double gap, Id limit) {
    Topology topo(m);
    Atlas out;
    out.uvs = uv;
    out.stats = measure(topo, out, resolution, gap, limit);
    return out;
}
} // namespace remi_uv
