#include "internal.h"
#include <Eigen/Eigenvalues>

namespace remi_uv {
namespace {
// A thin shell has a single strong normal direction, even when the normals
// on opposite sides cancel. Use triangle area, not sample count.
Position axis(const Topology &topo, const std::vector<Id> &faces) {
    Eigen::Matrix3d tensor = Eigen::Matrix3d::Zero();
    double area = 0;
    for (Id f : faces) {
        auto n = topo.normals[f];
        Eigen::Vector3d v(n.x, n.y, n.z);
        tensor += topo.area[f] * v * v.transpose();
        area += topo.area[f];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(tensor);
    if (eig.info() != Eigen::Success || eig.eigenvalues()[2] < 0.68 * area)
        return {};
    auto u = eig.eigenvectors().col(2);
    Position dir{u.x(), u.y(), u.z()};
    double lo = INFINITY, hi = -INFINITY;
    auto origin = topo.m.positions[topo.m.triangles[faces[0]][0]];
    for (Id f : faces)
        for (auto v : topo.m.triangles[f]) {
            double h = dot(topo.m.positions[v] - origin, dir);
            lo = std::min(lo, h);
            hi = std::max(hi, h);
        }
    return hi - lo < 0.19 * std::sqrt(area) ? dir : Position{};
}

// Connected components of the dual graph. A shell, a side of that shell,
// and the portion still connected after removing folds all use this walk.
template <class CanCross>
std::vector<Id> walk(const Topology &topo, Id start, std::vector<Id> &labels, Id mark, CanCross crossable) {
    std::vector<Id> faces{start};
    Id previous = labels[start];
    labels[start] = mark;
    for (size_t j = 0; j < faces.size(); ++j) {
        Id f = faces[j];
        for (Id k = 0; k < 3; ++k) {
            Id b = topo.twin[3 * f + k], g = b / 3;
            if (b != none && labels[g] == previous && crossable(f, g)) {
                labels[g] = mark;
                faces.push_back(g);
            }
        }
    }
    return faces;
}
bool connected(Id, Id) {
    return true;
}

// Diffuse only the facing signal over the surface. Adjacent layers can be
// closer than the sampling interval and must not influence one another.
void sides(const Topology &topo, const std::vector<Id> &shell, Position dir, std::vector<double> &h,
           std::vector<double> &side) {
    const auto &m = topo.m;
    for (Id f : shell)
        h[f] = dot(topo.normals[f], dir);
    for (int iter = 0; iter < 20; ++iter) {
        for (Id f : shell) {
            side[f] = h[f];
            for (Id k = 0; k < 3; ++k) {
                Id b = topo.twin[3 * f + k];
                if (b != none)
                    side[f] += (h[b / 3] - h[f]) / 6.;
            }
        }
        for (Id f : shell)
            h[f] = side[f];
    }
    // Local binary energy descent. Prefer short cuts on bends over long
    // jagged cuts through the front or back. Both terms have length units.
    for (Id f : shell)
        side[f] = h[f] > 0 ? 1 : -1;
    for (int iter = 0; iter < 8; ++iter) {
        bool changed = false;
        for (Id f : shell) {
            double score = h[f] * std::sqrt(topo.area[f]);
            auto t = m.triangles[f];
            for (Id k = 0; k < 3; ++k) {
                Id b = topo.twin[3 * f + k];
                if (b == none)
                    continue;
                double d = dot(topo.normals[f], topo.normals[b / 3]);
                double len = norm(m.positions[t[k]] - m.positions[t[(k + 1) % 3]]);
                score += .20 * side[b / 3] * len / (1. + 8. * (1. - d));
            }
            if (score * side[f] < 0) {
                side[f] = -side[f];
                changed = true;
            }
        }
        if (!changed)
            break;
    }
}

std::vector<Island> panels(const Topology &topo) {
    const auto &m = topo.m;
    Id n = m.triangles.size();
    std::vector<Id> labels(n, none);
    std::vector<double> h(n), side(n);
    std::vector<Island> parts;
    for (Id start = 0; start < n; ++start) {
        if (labels[start] != none)
            continue;
        auto shell = walk(topo, start, labels, start, connected);
        if (shell.size() < 512)
            continue;
        Position dir = axis(topo, shell);
        if (norm(dir) < 0.5)
            continue;
        sides(topo, shell, dir, h, side);
        // A quad on a vertical wall may straddle the sign transition.
        // Classify its triangles together, or a single diagonal could
        // reconnect opposite sides of a closed object.
        if (!m.polygons.empty()) {
            std::unordered_map<Id, double> vote;
            for (Id f : shell)
                vote[m.polygons[f]] += topo.area[f] * side[f];
            for (Id f : shell)
                side[f] = vote[m.polygons[f]] > 0. ? 1. : -1.;
        }
        for (Id first : shell) {
            if (labels[first] != start)
                continue;
            auto faces = walk(topo, first, labels, n, [&](Id f, Id g) {
                if (!m.materials.empty() && m.materials[f] != m.materials[g])
                    return false;
                return side[f] == side[g];
            });
            if (faces.size() < 256 || faces.size() < shell.size() / 24)
                continue;
            Island p;
            for (Id f : faces)
                p.area += topo.area[f];
            p.faces = std::move(faces);
            parts.push_back(std::move(p));
        }
    }
    return parts;
}

// Trimming may disconnect a tip. Pack just the largest connected piece as
// one island and let the ordinary chart solver place the rest independently.
Island largest_piece(const Topology &topo, const Island &panel, std::vector<Id> &labels,
                     std::vector<Id> &index, bool segmented) {
    for (Id j = 0; j < panel.faces.size(); ++j) {
        labels[panel.faces[j]] = 0;
        index[panel.faces[j]] = j;
    }
    Island best;
    for (Id f : panel.faces) {
        if (labels[f] != 0)
            continue;
        auto faces = walk(topo, f, labels, none, connected);
        double area = 0;
        for (Id t : faces)
            area += topo.area[t];
        if (area > best.area) {
            best.area = area;
            best.faces = std::move(faces);
        }
    }
    double area = 0;
    for (Id f : best.faces) {
        const auto &c = panel.uv[index[f]];
        best.uv.push_back(c);
        area += .5 * cross(c[1] - c[0], c[2] - c[0]);
    }
    if (best.area < (segmented ? .82 : .9) * panel.area || !(area > 0.))
        return {};
    double scale = std::sqrt(best.area / area);
    for (auto &c : best.uv)
        for (auto &p : c)
            p = p * scale;
    return best;
}
} // namespace

std::vector<Island> surface_charts(const Topology &topo, const Options &o, Profile profile,
                                   std::vector<Id> &part_ids) {
    const auto &m = topo.m;
    Id n = m.triangles.size();
    // Keep explicit cut graphs and strict crease profiles on the general path.
    if (n < 512 || topo.irregular || !m.cuts.empty() || profile.sharp < 45. ||
        *std::min_element(topo.area.begin(), topo.area.end()) <= 0)
        return {};
    auto parts = panels(topo);
    size_t proposed = 0;
    for (const auto &p : parts)
        proposed += p.faces.size();
    if (proposed < n / 2)
        parts = find_parts(topo, part_ids);
    bool segmented = !part_ids.empty();
    if (parts.empty())
        return {};
    solve_sheets(topo, profile, o.threads, parts, segmented);
    std::vector<Island> out;
    std::vector<Id> owner(n, none), index(n);
    size_t kept = 0;
    for (auto &part : parts) {
        if (part.faces.empty())
            continue;
        auto best = largest_piece(topo, part, owner, index, segmented);
        if (best.faces.empty())
            continue;
        kept += best.faces.size();
        out.push_back(std::move(best));
    }
    if (kept < (segmented ? n / 5 : n / 2))
        return {};
    for (Id i = 0; i < out.size(); ++i)
        for (Id f : out[i].faces)
            owner[f] = i;
    if (!m.polygons.empty()) {
        for (auto s : topo.sides) {
            Id b = topo.twin[3 * s.t + s.k];
            if (b != none && polygon(m, s.t) == polygon(m, b / 3) && owner[s.t] != owner[b / 3])
                return {};
        }
    }
    if (kept == n)
        return out;
    Mesh rest;
    std::vector<Id> mapping;
    rest.positions = m.positions;
    for (Id i = 0; i < n; ++i)
        if (owner[i] == none) {
            mapping.push_back(i);
            rest.triangles.push_back(m.triangles[i]);
            if (!m.polygons.empty())
                rest.polygons.push_back(m.polygons[i]);
            if (!m.materials.empty())
                rest.materials.push_back(m.materials[i]);
        }
    Topology rim(rest);
    auto groups = group(rim, o, 0);
    auto pieces = flatten(rim, groups, o.threads);
    for (auto &piece : pieces) {
        for (Id &f : piece.faces)
            f = mapping[f];
        out.push_back(std::move(piece));
    }
    attach(topo, profile, out);
    return out;
}
} // namespace remi_uv
