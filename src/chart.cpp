#include "internal.h"
#include <set>

namespace remi_uv {
Topology::Topology(const Mesh &mesh) : m(mesh) {
    auto n = m.triangles.size();
    if (!n || n > INT32_MAX / 4 || m.positions.empty() || m.positions.size() > INT32_MAX ||
        (!m.polygons.empty() && m.polygons.size() != n) || (!m.materials.empty() && m.materials.size() != n))
        throw std::invalid_argument(
            "Expected positions, triangles and optional per-triangle polygon/material IDs");
    for (auto p : m.positions)
        if (!std::isfinite(dot(p, p)))
            throw std::invalid_argument("Non-finite mesh positions");
    sides.reserve(3 * n);
    twin.resize(3 * n, none);
    for (Id i = 0; i < n; ++i) {
        auto t = m.triangles[i];
        for (Id k = 0; k < 3; ++k) {
            if (t[k] >= m.positions.size() || t[k] == t[(k + 1) % 3])
                throw std::invalid_argument("Invalid triangle index");
            sides.push_back({edge(t[k], t[(k + 1) % 3]), i, k});
        }
        auto a = m.positions[t[1]] - m.positions[t[0]], b = m.positions[t[2]] - m.positions[t[0]];
        auto normal = cross(a, b) * 0.5;
        if (!std::isfinite(dot(normal, normal)))
            throw std::invalid_argument("Mesh exceeds coordinate range");
        area.push_back(norm(normal));
        normals.push_back(unit(normal));
    }
    std::sort(sides.begin(), sides.end(),
              [](auto a, auto b) { return std::tie(a.key, a.t) < std::tie(b.key, b.t); });
    for (size_t i = 0, j; i < sides.size(); i = j) {
        j = i + 1;
        while (j < sides.size() && sides[j].key == sides[i].key)
            ++j;
        if (j - i == 2) {
            auto a = sides[i], b = sides[i + 1];
            if (m.triangles[a.t][a.k] != m.triangles[b.t][b.k]) {
                twin[3 * a.t + a.k] = 3 * b.t + b.k;
                twin[3 * b.t + b.k] = 3 * a.t + a.k;
            } else
                irregular = true;
        } else if (j - i > 2)
            irregular = true;
    }
}

static Profile preset(const std::string &p) {
    // Crease angle, maximum area-weighted normal dispersion, distortion.
    if (p == "LIGHTMAP")
        return {42, 0.115, 2.6};
    if (p == "HARD_SURFACE")
        return {38, 0.135, 3.2};
    if (p == "NORMAL_BAKE")
        return {52, 0.17, 3.0};
    if (p == "SCAN")
        return {68, 0.19, 3.5};
    if (p == "ORGANIC")
        return {82, 0.28, 5.0};
    if (p == "TEXTURE_PAINT")
        return {76, 0.26, 5.0};
    if (p == "BALANCED")
        return {58, 0.195, 4.0};
    throw std::invalid_argument("Unknown UV profile");
}

struct Link {
    Edge pair;
    double length, bend;
    bool blocked;
};

static Node join(const Node &a, const Node &b, Edge ids, double length) {
    return {a.normal + b.normal, a.area + b.area, a.perimeter + b.perimeter - 2 * length, ids[0], ids[1],
            a.count + b.count};
}

Groups group(const Topology &topo, const Options &options, Id variant) {
    const Mesh &m = topo.m;
    Groups g;
    g.profile = preset(options.profile);
    if (variant > 0)
        g.profile.spread *= variant % 2 ? 1.26 : 0.76;
    auto &nodes = g.nodes;
    Id n = m.triangles.size();
    nodes.reserve(2 * n);
    std::vector<Id> parent(2 * n, none);
    std::vector<Link> links;
    links.reserve(topo.sides.size() / 2);
    std::set<Edge> locks;
    for (auto [a, b] : m.cuts) {
        if (a >= m.positions.size() || b >= m.positions.size() || a == b)
            throw std::invalid_argument("Invalid seam index");
        locks.insert(edge(a, b));
    }
    for (Id t = 0; t < n; ++t) {
        if (topo.area[t] <= 0)
            throw std::invalid_argument("Zero-area triangle " + std::to_string(t) +
                                        ". Clean up degenerate faces before unwrapping.");
        nodes.push_back({topo.normals[t] * topo.area[t], topo.area[t]});
    }
    double crease = std::cos(g.profile.sharp * 0.017453292519943295);
    // Keep an entire polygon in one leaf. A hidden triangulation diagonal
    // must never become a seam on a Blender quad or ngon.
    std::unordered_map<Id, Id> polys;
    for (auto s : topo.sides) {
        auto [a, b] = s.key;
        double len = norm(m.positions[a] - m.positions[b]);
        Id t = s.t, h = topo.twin[3 * t + s.k], u = h / 3;
        if (h != none && polygon(m, t) == polygon(m, u)) {
            if (locks.count(s.key) || (!m.materials.empty() && m.materials[t] != m.materials[u]))
                throw std::invalid_argument("A cut or material change crosses an internal polygon diagonal");
            continue;
        }
        nodes[t].perimeter += len;
        if (h == none || u < t)
            continue;
        bool material = !m.materials.empty() && m.materials[t] != m.materials[u];
        auto na = topo.normals[t], nb = topo.normals[u];
        double d = std::clamp(dot(na, nb), -1., 1.);
        const auto &tri = m.triangles[t];
        auto dir = m.positions[tri[(s.k + 1) % 3]] - m.positions[tri[s.k]];
        // Cutting inward creases hides joins in recesses. Explicit material
        // and seam barriers survive all subsequent contractions.
        double bend = (1. - d) * (dot(cross(na, nb), dir) < 0. ? 1.6 : 1.);
        links.push_back({edge(t, u), len, bend * len, material || locks.count(s.key) != 0 || d < crease});
    }
    if (!m.polygons.empty()) {
        for (Id i = 0; i < n; ++i) {
            auto [it, first] = polys.emplace(m.polygons[i], i);
            if (!first) {
                Id j = it->second;
                Id next = Id(nodes.size());
                nodes.push_back(join(nodes[j], nodes[i], {j, i}, 0.));
                parent[i] = parent[j] = it->second = next;
            }
        }
        for (auto &l : links)
            l.pair = edge(polys.at(polygon(m, l.pair[0])), polys.at(polygon(m, l.pair[1])));
    }
    // Store the hierarchy so a failed parameterization can be split back
    // along a connected, geometry-aware boundary instead of isolated faces.
    std::vector<Id> used(2 * n);
    std::vector<std::pair<double, Id>> order;
    for (Id round = 1; !links.empty(); ++round) {
        std::sort(links.begin(), links.end(), [](const Link &a, const Link &b) { return a.pair < b.pair; });
        size_t keep = 0;
        for (auto l : links) {
            if (l.pair[0] == l.pair[1])
                continue;
            if (keep && links[keep - 1].pair == l.pair) {
                auto &p = links[keep - 1];
                p.length += l.length;
                p.bend += l.bend;
                p.blocked |= l.blocked;
            } else
                links[keep++] = l;
        }
        links.resize(keep);
        order.clear();
        for (Id i = 0; i < links.size(); ++i) {
            const auto &l = links[i];
            if (l.blocked)
                continue;
            auto [x, y] = l.pair;
            auto &a = nodes[x], &b = nodes[y];
            double d = std::clamp(dot(unit(a.normal), unit(b.normal)), -1., 1.);
            double area = a.area + b.area;
            double spread = 1. - norm(a.normal + b.normal) / area;
            if (d < 0.08 || spread > g.profile.spread)
                continue;
            if (a.count + b.count > 32000 && spread > 0.00001)
                continue;
            double ratio = l.length / std::max(l.length, std::min(a.perimeter, b.perimeter));
            double compact = (a.perimeter + b.perimeter - 2 * l.length) / std::sqrt(area);
            // Lower cost for shared borders and compact patches. Angle and
            // length are dimensionless so the same rules work at any scale.
            double cost =
                (0.12 + 1. - d + 2.5 * l.bend / l.length + 0.25 * spread + 0.012 * compact) / (0.18 + ratio);
            if (variant) {
                // Explore different near-ties deterministically on small meshes.
                uint32_t h = (x * 0x85ebca6bu) ^ (y * 0xc2b2ae35u) ^ (variant * 0x9e3779b9u);
                h ^= h >> 16;
                h *= 0x7feb352du;
                h ^= h >> 15;
                cost *= 1. + 0.16 * (h & 0xffff) / 65535.;
            }
            order.emplace_back(cost, i);
        }
        if (order.empty())
            break;
        std::sort(order.begin(), order.end());
        for (auto [cost, i] : order) {
            auto l = links[i];
            auto [a, b] = l.pair;
            if (used[a] == round || used[b] == round)
                continue;
            used[a] = used[b] = round;
            parent[a] = parent[b] = Id(nodes.size());
            nodes.push_back(join(nodes[a], nodes[b], l.pair, l.length));
        }
        for (auto &l : links) {
            for (auto &id : l.pair)
                if (parent[id] != none)
                    id = parent[id];
            if (l.pair[1] < l.pair[0])
                std::swap(l.pair[0], l.pair[1]);
        }
    }
    for (Id i = 0; i < nodes.size(); ++i)
        if (parent[i] == none)
            g.roots.push_back(i);
    return g;
}

Atlas unwrap(const Mesh &m, const Options &o) {
    if (o.resolution < 16 || o.resolution > 16384 || !(o.gap >= 0 && o.gap < o.resolution) || o.threads < 0 ||
        o.threads > 64)
        throw std::invalid_argument("Invalid UV resolution, gap or thread count");
    Topology topo(m);
    Atlas out;
    auto profile = preset(o.profile);
    try {
        Atlas result;
        auto panels = surface_charts(topo, o, profile, result.part_ids);
        if (!panels.empty()) {
            result.uvs = pack(panels, o);
            result.stats = measure(topo, result, o.resolution, o.gap, 4096);
            if (result.stats.valid && result.stats.p95 <= 1.20) {
                result.classification = result.part_ids.empty() ? "SHEET" : "PARTS";
                return result;
            }
        }
    } catch (const std::runtime_error &) {
        // Retry with general grouping when whole sheets cannot be packed.
    }
    double best = -INFINITY;
    const Id attempts = m.triangles.size() < 600 ? 6 : m.triangles.size() < 3000 ? 2 : 1;
    for (Id variant = 0; variant < attempts; ++variant) {
        auto groups = group(topo, o, variant);
        auto islands = flatten(topo, groups, o.threads);
        Atlas candidate;
        try {
            candidate.uvs = pack(islands, o);
        } catch (const std::runtime_error &) {
            if (out.stats.valid || variant + 1 < attempts)
                continue;
            throw;
        }
        candidate.stats = measure(topo, candidate, o.resolution, o.gap, 4096);
        const auto &s = candidate.stats;
        double score =
            s.valid ? s.occupancy - 0.02 * (s.p95 - 1.) - 0.08 * double(s.charts) / s.triangles : -1.;
        if (score > best) {
            out = std::move(candidate);
            best = score;
        }
        if (best > 0.76 || islands.size() <= 2)
            break;
    }
    if (!out.stats.valid)
        throw std::runtime_error(
            "Final UV verification failed (" + std::to_string(out.stats.overlaps.size()) + " overlaps, " +
            std::to_string(out.stats.flipped) + " flips, " + std::to_string(out.stats.collapsed) +
            " collapsed triangles, gap " + std::to_string(out.stats.minimum_gap) + " px)");
    return out;
}
} // namespace remi_uv
