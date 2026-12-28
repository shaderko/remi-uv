// Adapted from the Remi Blender add-on's UV geometry queries, GPL-3.0-or-later.
#pragma once
#include "remi_uv.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace remi_uv {
inline double dot(Point a, Point b) {
    return a.x * b.x + a.y * b.y;
}
inline double cross(Point a, Point b) {
    return a.x * b.y - a.y * b.x;
}

struct Bounds {
    Point low{INFINITY, INFINITY}, high{-INFINITY, -INFINITY};
    void add(Point p) {
        low.x = std::min(low.x, p.x);
        low.y = std::min(low.y, p.y);
        high.x = std::max(high.x, p.x);
        high.y = std::max(high.y, p.y);
    }
    void add(const Bounds &b) {
        add(b.low);
        add(b.high);
    }
    double distance2(const Bounds &b) const {
        double x = std::max(0.0, std::max(low.x - b.high.x, b.low.x - high.x));
        double y = std::max(0.0, std::max(low.y - b.high.y, b.low.y - high.y));
        return x * x + y * y;
    }
};

// Median-split BVH bounds both ordinary atlases and pathological stacked inputs.
class Tree {
    struct Node {
        Bounds bounds;
        int start, end, left = -1, right = -1;
    };
    std::vector<Node> nodes;
    std::vector<int> order;
    const std::vector<Bounds> &boxes;
    int build(int start, int end) {
        int index = static_cast<int>(nodes.size());
        nodes.push_back(Node{});
        nodes[index].start = start;
        nodes[index].end = end;
        for (int i = start; i < end; ++i)
            nodes[index].bounds.add(boxes[order[i]]);
        if (end - start <= 8)
            return index;
        const Bounds bounds = nodes[index].bounds;
        bool x = bounds.high.x - bounds.low.x >= bounds.high.y - bounds.low.y;
        int middle = (start + end) / 2;
        std::nth_element(
            order.begin() + start, order.begin() + middle, order.begin() + end, [&](int a, int b) {
                double ca = x ? boxes[a].low.x + boxes[a].high.x : boxes[a].low.y + boxes[a].high.y;
                double cb = x ? boxes[b].low.x + boxes[b].high.x : boxes[b].low.y + boxes[b].high.y;
                return ca == cb ? a < b : ca < cb;
            });
        int left = build(start, middle), right = build(middle, end);
        nodes[index].left = left;
        nodes[index].right = right;
        return index;
    }
    template <class Radius, class Visit>
    bool queryNode(int index, const Bounds &box, Radius &radius, Visit &visit) const {
        const Node &node = nodes[index];
        if (node.bounds.distance2(box) > radius())
            return true;
        if (node.left < 0) {
            for (int i = node.start; i < node.end; ++i)
                if (boxes[order[i]].distance2(box) <= radius() && !visit(order[i]))
                    return false;
            return true;
        }
        return queryNode(node.left, box, radius, visit) && queryNode(node.right, box, radius, visit);
    }

  public:
    explicit Tree(const std::vector<Bounds> &input) : boxes(input) {
        order.resize(input.size());
        std::iota(order.begin(), order.end(), 0);
        nodes.reserve(input.size() * 2);
        if (!input.empty())
            build(0, static_cast<int>(input.size()));
    }
    template <class Radius, class Visit> bool query(const Bounds &box, Radius radius, Visit visit) const {
        return nodes.empty() || queryNode(0, box, radius, visit);
    }
};

inline bool overlap(const std::array<Point, 3> &a, const std::array<Point, 3> &b) {
    for (const auto *triangle : {&a, &b})
        for (int e = 0; e < 3; ++e) {
            Point edge = (*triangle)[(e + 1) % 3] - (*triangle)[e];
            double length = std::sqrt(dot(edge, edge));
            if (length == 0.0)
                continue;
            Point axis{-edge.y / length, edge.x / length};
            double amin = INFINITY, amax = -INFINITY, bmin = INFINITY, bmax = -INFINITY;
            for (int k = 0; k < 3; ++k) {
                double av = dot(a[k], axis), bv = dot(b[k], axis);
                amin = std::min(amin, av);
                amax = std::max(amax, av);
                bmin = std::min(bmin, bv);
                bmax = std::max(bmax, bv);
            }
            // The solver checks charts in object units, before packing.
            // Avoid reporting roundoff on a shared edge as an intersection.
            double eps = 1.e-12 * std::max({std::abs(amin), std::abs(amax), std::abs(bmin), std::abs(bmax)});
            if (std::min(amax, bmax) - std::max(amin, bmin) <= eps)
                return false;
        }
    return true;
}

inline Point closest(Point p, Point a, Point b) {
    Point d = b - a;
    double length2 = dot(d, d);
    return a + d * (length2 > 0.0 ? std::max(0.0, std::min(1.0, dot(p - a, d) / length2)) : 0.0);
}

inline std::pair<Point, Point> closest_pair(Point a, Point b, Point c, Point d) {
    Point ab = b - a, cd = d - c;
    double det = cross(ab, cd);
    if (std::abs(det) > 1.0e-30) {
        double t = cross(c - a, cd) / det, u = cross(c - a, ab) / det;
        if (t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0) {
            Point p = a + ab * t;
            return {p, p};
        }
    }
    std::array<std::pair<Point, Point>, 4> pairs{
        {{a, closest(a, c, d)}, {b, closest(b, c, d)}, {closest(c, a, b), c}, {closest(d, a, b), d}}};
    return *std::min_element(
        pairs.begin(), pairs.end(), [](const std::pair<Point, Point> &p, const std::pair<Point, Point> &q) {
            return dot(p.first - p.second, p.first - p.second) < dot(q.first - q.second, q.first - q.second);
        });
}

} // namespace remi_uv
