#include "internal.h"

namespace remi_uv {
namespace {
Point turn(Point p, int quarter) {
    switch (quarter) {
    case 1:
        return {-p.y, p.x};
    case 2:
        return {-p.x, -p.y};
    case 3:
        return {p.y, -p.x};
    default:
        return p;
    }
}
Point rotate(Point a, Point b) {
    return {dot(a, b), cross(b, a)};
}

// Align each island to a low-area bounding rectangle. Running the angle
// search on the convex hull makes its cost independent of interior tessellation.
Point align(Island &island) {
    std::vector<Point> pts, hull;
    for (auto &c : island.uv)
        pts.insert(pts.end(), c.begin(), c.end());
    std::sort(pts.begin(), pts.end(),
              [](Point a, Point b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
    for (int dir = 0; dir < 2; ++dir) {
        size_t start = hull.size();
        for (auto p : pts) {
            while (hull.size() > start + 1 &&
                   cross(hull.back() - hull[hull.size() - 2], p - hull.back()) <= 0)
                hull.pop_back();
            hull.push_back(p);
        }
        hull.pop_back();
        std::reverse(pts.begin(), pts.end());
    }
    double best = INFINITY;
    Point axis{1, 0}, offset{}, size{};
    auto consider = [&](Point direction) {
        Bounds box;
        for (auto p : hull)
            box.add(rotate(p, direction));
        auto d = box.high - box.low;
        double score = d.x * d.y;
        if (score < best) {
            best = score;
            axis = direction;
            offset = box.low;
            size = d;
        }
    };
    consider(axis);
    for (size_t i = 0; i < hull.size(); i += 1 + hull.size() / 128) {
        auto v = hull[(i + 1) % hull.size()] - hull[i];
        if (norm(v) > 0.)
            consider(v * (1. / norm(v)));
    }
    if (!std::isfinite(best) || size.x <= 0 || size.y <= 0)
        throw std::runtime_error("Degenerate UV island");
    for (auto &c : island.uv)
        for (auto &p : c)
            p = rotate(p, axis) - offset;
    return size;
}

struct Placement {
    int quarter = 0;
    Point offset;
};
struct Column {
    double bottom = INFINITY, top = -INFINITY;
};
struct Shape {
    Point size;
    std::vector<std::pair<Point, Point>> boundary;
};

// Rasterize only island silhouettes. For each column retain the entire
// continuous y interval hit by any edge, including the requested clearance.
// A sub-pixel triangle cannot disappear between raster sample points.
std::vector<Column> silhouette(const Shape &shape, bool rotate90, double scale, double pad) {
    double width = (rotate90 ? shape.size.y : shape.size.x) * scale + 2 * pad;
    int count = int(std::ceil(width));
    std::vector<Column> cols(count);
    auto transform = [&](Point p) {
        return (rotate90 ? Point{shape.size.y - p.y, p.x} : p) * scale + Point{pad, pad};
    };
    for (auto [u, v] : shape.boundary) {
        auto a = transform(u), b = transform(v);
        if (a.x > b.x)
            std::swap(a, b);
        int start = std::max(0, int(std::floor(a.x - pad)));
        int stop = std::min(count - 1, int(std::floor(b.x + pad)));
        for (int x = start; x <= stop; ++x) {
            double y0 = a.y, y1 = b.y;
            if (b.x - a.x > 1e-14) {
                double k = (b.y - a.y) / (b.x - a.x);
                y0 += std::max(0., x - pad - a.x) * k;
                y1 -= std::max(0., b.x - (x + 1. + pad)) * k;
            }
            cols[x].bottom = std::min(cols[x].bottom, std::min(y0, y1) - pad);
            cols[x].top = std::max(cols[x].top, std::max(y0, y1) + pad);
        }
    }
    return cols;
}

struct Pocket {
    int x, w;
    double y, h;
};

// Capture conservative empty rectangles below a newly placed silhouette.
// Retain a disjoint set. Later islands can use them without raising the skyline.
static void capture(std::vector<Pocket> &holes, const std::vector<double> &skyline, int x, double y,
                    const std::vector<Column> &cols) {
    int n = int(cols.size());
    if (n < 4)
        return;
    for (int i = 0; i < n;) {
        double lo = skyline[x + i], hi = y + cols[i].bottom;
        if (hi - lo < 3) {
            ++i;
            continue;
        }
        double best = 0;
        Pocket hole{};
        for (int j = i; j < n; ++j) {
            lo = std::max(lo, skyline[x + j]);
            hi = std::min(hi, y + cols[j].bottom);
            if (hi - lo < 3)
                break;
            double area = (j - i + 1) * (hi - lo);
            if (area > best && j - i >= 2) {
                best = area;
                hole = {x + i, j - i + 1, lo, hi - lo};
            }
        }
        if (best > 0) {
            holes.push_back(hole);
            i += hole.w;
        } else
            ++i;
    }
}

static bool insert(std::vector<Pocket> &holes, Point size, double scale, double pad, double unit,
                   Placement &place) {
    double best = INFINITY;
    size_t index = 0;
    int turn = 0, width = 0;
    double height = 0;
    for (size_t i = 0; i < holes.size(); ++i) {
        auto h = holes[i];
        for (int r = 0; r < 2; ++r) {
            double w = (r ? size.y : size.x) * scale * unit + 2 * pad;
            double t = (r ? size.x : size.y) * scale * unit + 2 * pad;
            if (w > h.w || t > h.h)
                continue;
            double cost = h.w * h.h;
            if (cost < best) {
                best = cost;
                index = i;
                turn = r;
                width = int(std::ceil(w));
                height = t;
            }
        }
    }
    if (!std::isfinite(best))
        return false;
    auto h = holes[index];
    holes[index] = holes.back();
    holes.pop_back();
    place = {turn, {h.x / unit + (turn ? size.y * scale : 0.), h.y / unit}};
    if (h.w - width >= 2)
        holes.push_back({h.x + width, h.w - width, h.y, h.h});
    if (h.h - height >= 2)
        holes.push_back({h.x, width, h.y + height, h.h - height});
    return true;
}

bool layout(const std::vector<Shape> &shapes, const std::vector<size_t> &order, int grid, double gap,
            double scale, std::vector<Placement> &out) {
    std::vector<double> skyline(grid, 0.);
    double unit = grid / (1. + gap), pad = gap * unit * 0.5;
    std::vector<Pocket> holes;
    for (size_t id : order) {
        const auto &shape = shapes[id];
        if (shapes.size() > 30 && insert(holes, shape.size, scale, pad, unit, out[id]))
            continue;
        int best_x = -1, rotation = 0;
        double best_y = 0, best_cost = INFINITY;
        std::vector<Column> best;
        for (int r = 0; r < 2; ++r) {
            double w = (r ? shape.size.y : shape.size.x) * scale * unit + 2 * pad;
            double h = (r ? shape.size.x : shape.size.y) * scale * unit + 2 * pad;
            if (w > grid || h > grid)
                continue;
            auto cols = silhouette(shape, r, scale * unit, pad);
            if (cols.empty())
                continue;
            int n = int(cols.size());
            for (int flip = 0; flip < 2; ++flip) {
                if (flip) {
                    std::reverse(cols.begin(), cols.end());
                    for (auto &c : cols)
                        c = {h - c.top, h - c.bottom};
                }
                for (int x = 0; x + n <= grid; ++x) {
                    double y = 0, base = 0;
                    for (int j = 0; j < n; ++j) {
                        y = std::max(y, skyline[x + j] - cols[j].bottom);
                        base += skyline[x + j];
                    }
                    if (y + h > grid + 1e-9)
                        continue;
                    double cost = y + h + 0.38 * (y - base / n) + 0.0001 * x;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_x = x;
                        best_y = y;
                        rotation = r + 2 * flip;
                        best = cols;
                    }
                }
            }
        }
        if (best_x < 0)
            return false;
        if (shapes.size() > 30)
            capture(holes, skyline, best_x, best_y, best);
        for (size_t j = 0; j < best.size(); ++j)
            skyline[best_x + j] = std::max(skyline[best_x + j], best_y + best[j].top);
        Point d = turn(shape.size, rotation) * scale;
        // Reversing raster columns reflects about their rounded outer edge.
        double width = std::abs(d.x) * unit + 2 * pad;
        double shift = rotation >= 2 ? std::ceil(width) - width : 0.;
        out[id] = {rotation,
                   {(best_x + shift) / unit - std::min(0., d.x), best_y / unit - std::min(0., d.y)}};
    }
    return true;
}
} // namespace

std::vector<Corners> pack(std::vector<Island> &islands, const Options &o) {
    if (islands.empty())
        throw std::invalid_argument("No islands to pack");
    std::vector<Shape> shapes;
    double area = 0, largest = 0;
    size_t faces = 0;
    for (auto &island : islands) {
        Shape shape;
        shape.size = align(island);
        largest = std::max({largest, shape.size.x, shape.size.y});
        area += island.area;
        faces += island.uv.size();
        // Keep only boundary edges, cancelling shared edges of the flattening.
        using Key = std::array<double, 4>;
        std::vector<Key> edges;
        edges.reserve(3 * island.uv.size());
        for (auto t : island.uv)
            for (int k = 0; k < 3; ++k) {
                Point a = t[k], b = t[(k + 1) % 3];
                if (std::tie(a.x, a.y) > std::tie(b.x, b.y))
                    std::swap(a, b);
                edges.push_back({a.x, a.y, b.x, b.y});
            }
        std::sort(edges.begin(), edges.end());
        for (size_t i = 0, j; i < edges.size(); i = j) {
            for (j = i + 1; j < edges.size() && edges[i] == edges[j]; ++j) {
            }
            if (j - i == 2)
                continue;
            auto [x, y, a, b] = edges[i];
            shape.boundary.push_back({{x, y}, {a, b}});
        }
        shapes.push_back(std::move(shape));
    }
    size_t n = islands.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<Placement> trial(n), best;
    double scale = 0;
    // The pixel setting is an edge-to-edge gap. Guard float32 rounding.
    double gap = (o.gap + 0.002) / o.resolution;
    int grid = n < 32 ? 512 : n < 500 ? 640 : 384;
    if (n == 1) {
        scale = 1. / largest;
        best.resize(1);
    } else {
        for (int variant = 0; variant < (n > 1000 ? 1 : 2); ++variant) {
            auto weight = [&](size_t i) {
                auto d = shapes[i].size;
                return variant == 0 ? std::max(d.x, d.y) + 0.35 * std::min(d.x, d.y) : d.x * d.y;
            };
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t i, size_t j) { return weight(i) > weight(j); });
            double lo = scale, hi = std::min(1. / largest, 1. / std::sqrt(area));
            for (int i = 0; i < (n < 32 ? 17 : 10); ++i) {
                double mid = 0.5 * (lo + hi);
                if (layout(shapes, order, grid, gap, mid, trial)) {
                    lo = scale = mid;
                    best = trial;
                } else
                    hi = mid;
            }
        }
    }
    if (!scale)
        throw std::runtime_error("Cannot fit " + std::to_string(n) +
                                 " UV islands. Increase texture size or reduce the pixel gap.");
    std::vector<Corners> result(faces);
    for (size_t i = 0; i < n; ++i) {
        auto &island = islands[i];
        auto placement = best[i];
        for (size_t t = 0; t < island.faces.size(); ++t) {
            for (int k = 0; k < 3; ++k) {
                Point q = turn(island.uv[t][k], placement.quarter) * scale + placement.offset;
                result[island.faces[t]][k] = {float(q.x), float(q.y)};
            }
        }
    }
    return result;
}
} // namespace remi_uv
