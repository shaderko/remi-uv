#include "internal.h"
#include <Eigen/SparseCholesky>
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace remi_uv {
namespace {
using Index = std::array<int, 3>;
struct Local {
    std::vector<Index> tris;
    std::vector<Position> xyz;
    std::vector<Point> uv;
    std::vector<int> boundary;
};

// Two fixed boundary points remove similarity freedom on free charts.
// For broad sheets, use soft constraints to the whole projection instead.
// This prevents the fit drifting or shrinking around a hole or narrow neck.
bool solve(Local &chart, bool sheet = false) {
    if (chart.boundary.size() < 2 || chart.xyz.size() > size_t(INT32_MAX / 2))
        return false;
    const auto &xyz = chart.xyz;
    auto farthest = [&](int source) {
        double best = -1.;
        int result = -1;
        for (int i : chart.boundary) {
            Position v = xyz[i] - xyz[source];
            if (dot(v, v) > best) {
                best = dot(v, v);
                result = i;
            }
        }
        return result;
    };
    int a = -1, b = -1;
    if (!sheet) {
        a = farthest(chart.boundary.front());
        b = farthest(a);
        if (a == b)
            return false;
    }
    int n = int(xyz.size());
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(18 * chart.tris.size());
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(2 * n);
    auto add = [&](int i, int j, double val) {
        if (i / 2 == a || i / 2 == b)
            return;
        if (j / 2 == a || j / 2 == b) {
            if (j == 2 * b)
                rhs[i] -= val;
            return;
        }
        if (i >= j)
            entries.emplace_back(i, j, val);
    };
    if (sheet) {
        constexpr double weight = 5e-5;
        for (int i = 0; i < n; ++i) {
            entries.emplace_back(2 * i, 2 * i, weight);
            entries.emplace_back(2 * i + 1, 2 * i + 1, weight);
            rhs[2 * i] = weight * chart.uv[i].x;
            rhs[2 * i + 1] = weight * chart.uv[i].y;
        }
    } else {
        for (int pin : {a, b})
            for (int d : {0, 1})
                entries.emplace_back(2 * pin + d, 2 * pin + d, 1.);
        rhs[2 * b] = 1.;
    }
    // Cauchy-Riemann energy as the cotangent form minus twice signed area.
    for (auto t : chart.tris) {
        auto area = norm(cross(xyz[t[1]] - xyz[t[0]], xyz[t[2]] - xyz[t[0]]));
        if (!(area > 0.))
            return false;
        for (int k = 0; k < 3; ++k) {
            int i = t[k], j = t[(k + 1) % 3], h = t[(k + 2) % 3];
            double cot = dot(xyz[i] - xyz[h], xyz[j] - xyz[h]) / area;
            for (int d : {0, 1}) {
                int u = 2 * i + d, v = 2 * j + d;
                add(u, u, cot);
                add(v, v, cot);
                add(u, v, -cot);
                add(v, u, -cot);
            }
            add(2 * i, 2 * j + 1, -1.);
            add(2 * j + 1, 2 * i, -1.);
            add(2 * i + 1, 2 * j, 1.);
            add(2 * j, 2 * i + 1, 1.);
        }
    }
    Eigen::SparseMatrix<double> matrix(2 * n, 2 * n);
    matrix.setFromTriplets(entries.begin(), entries.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(matrix);
    if (solver.info() != Eigen::Success)
        return false;
    Eigen::VectorXd result = solver.solve(rhs);
    if (solver.info() != Eigen::Success || !result.allFinite())
        return false;
    for (int i = 0; i < n; ++i)
        chart.uv[i] = {result[2 * i], result[2 * i + 1]};
    return true;
}

bool accept(Island &island, const Local &local, const Topology &topo, double limit) {
    island.uv.resize(local.tris.size());
    double area = 0, large = 0, small = 0;
    for (size_t i = 0; i < local.tris.size(); ++i) {
        auto &p = island.uv[i];
        for (int k = 0; k < 3; ++k)
            p[k] = local.uv[local.tris[i][k]];
        double signed_area = cross(p[1] - p[0], p[2] - p[0]) * 0.5;
        if (!(signed_area > 0.) || !std::isfinite(signed_area))
            return false;
        area += signed_area;
    }
    double factor = std::sqrt(island.area / area);
    for (size_t i = 0; i < island.uv.size(); ++i) {
        auto &p = island.uv[i];
        for (auto &q : p)
            q = q * factor;
        Id t = island.faces[i];
        double d = distortion(topo.m, t, p);
        double density = cross(p[1] - p[0], p[2] - p[0]) / (2 * topo.area[t]);
        if (d > limit || density < 0.24 || density > 4.0)
            large += topo.area[t];
        if (d > limit * 3 || density < 0.05 || density > 16.)
            small += topo.area[t];
    }
    if (large > 0.015 * island.area || small > 0.)
        return false;
    std::vector<Edge> pairs;
    return !intersecting(island.uv, pairs, 1);
}

// Do not split a whole panel just because a small curl folded back on
// itself. Return entire problematic polygons to the general chart solver.
bool trim_sheet(const Topology &topo, Profile profile, const Local &local, Island &island, bool parts) {
    const auto &m = topo.m;
    std::unordered_set<Id> rejected;
    std::vector<Corners> coords;
    std::vector<Id> faces;
    std::vector<double> cost;
    for (size_t i = 0; i < local.tris.size(); ++i) {
        auto t = local.tris[i];
        Id f = island.faces[i];
        Corners c{local.uv[t[0]], local.uv[t[1]], local.uv[t[2]]};
        double ratio = cross(c[1] - c[0], c[2] - c[0]) / (2 * topo.area[f]);
        double stretch = distortion(m, f, c);
        if (!(ratio >= .08 && ratio <= 10. && stretch <= 1.8 * profile.stretch)) {
            rejected.insert(polygon(m, f));
            continue;
        }
        coords.push_back(c);
        faces.push_back(f);
        cost.push_back(std::max(ratio, 1. / ratio) * stretch);
    }
    std::vector<Edge> pairs;
    Id limit = parts ? 50000 : 4096;
    intersecting(coords, pairs, limit, parts ? 1.e-6 * std::sqrt(island.area) : 0.);
    if (pairs.size() == limit)
        return false;
    for (auto [i, j] : pairs) {
        Id a = polygon(m, faces[i]), b = polygon(m, faces[j]);
        if (!rejected.count(a) && !rejected.count(b))
            rejected.insert(cost[i] > cost[j] ? a : b);
    }
    double original = island.area;
    island = {};
    for (size_t i = 0; i < faces.size(); ++i) {
        Id f = faces[i];
        if (rejected.count(polygon(m, f)))
            continue;
        island.faces.push_back(f);
        island.uv.push_back(coords[i]);
        island.area += topo.area[f];
    }
    return island.area >= (parts ? .80 : .90) * original;
}

struct Worker {
    const Topology &topo;
    const Groups &g;
    std::vector<int> index;
    std::vector<Id> member;
    Worker(const Topology &t, const Groups &groups)
        : topo(t), g(groups), index(t.m.positions.size(), -1), member(t.m.triangles.size(), none) {}

    Id stamp = 0;
    bool flatten_faces(Island &island, Position sum, bool sheet = false, bool parts = false) {
        Id root = stamp++;
        for (Id t : island.faces)
            member[t] = root;
        const Mesh &m = topo.m;
        Local local;
        local.tris.reserve(island.faces.size());
        bool polygon_only = true;
        for (Id t : island.faces) {
            Index ids;
            polygon_only &= polygon(m, t) == polygon(m, island.faces[0]);
            for (Id k = 0; k < 3; ++k) {
                Id v = m.triangles[t][k];
                if (index[v] < 0) {
                    index[v] = int(local.xyz.size());
                    local.xyz.push_back(m.positions[v]);
                }
                ids[k] = index[v];
                Id half = topo.twin[3 * t + k];
                if (half == none || member[half / 3] != root)
                    local.boundary.push_back(ids[k]);
            }
            local.tris.push_back(ids);
        }
        for (Id t : island.faces)
            for (Id v : m.triangles[t])
                index[v] = -1;
        Position n = unit(sum);
        Position u = unit(cross(n, std::abs(n.z) < 0.8 ? Position{0, 0, 1} : Position{0, 1, 0}));
        Position v = cross(n, u);
        for (Position p : local.xyz) {
            auto rel = p - local.xyz[0];
            local.uv.push_back({dot(rel, u), dot(rel, v)});
        }
        if (sheet) {
            if (norm(sum) < .999999 * island.area && !solve(local, true))
                return false;
            return trim_sheet(topo, g.profile, local, island, parts);
        }
        // Exactly planar regions need no linear system. A projection is
        // also useful if an ill-conditioned solve folds a boundary.
        bool flat = norm(sum) > 0.999999 * island.area;
        bool ok = flat && accept(island, local, topo, g.profile.stretch);
        if (!ok) {
            auto projected = local.uv;
            ok = solve(local) && accept(island, local, topo, g.profile.stretch);
            if (!ok && !flat) {
                local.uv = std::move(projected);
                ok = accept(island, local, topo, polygon_only ? 1e20 : g.profile.stretch);
            }
        }
        return ok;
    }

    void unwrap_node(Id root, std::vector<Island> &out) {
        const auto &node = g.nodes[root];
        Island island;
        island.area = node.area;
        island.faces.reserve(node.count);
        std::vector<Id> todo{root};
        while (!todo.empty()) {
            Id i = todo.back();
            todo.pop_back();
            if (g.nodes[i].first == none) {
                island.faces.push_back(i);
            } else {
                todo.push_back(g.nodes[i].second);
                todo.push_back(g.nodes[i].first);
            }
        }
        bool polygon_only = polygon(topo.m, island.faces.front()) == polygon(topo.m, island.faces.back());
        if (flatten_faces(island, node.normal))
            out.push_back(std::move(island));
        else if (polygon_only)
            throw std::runtime_error("Cannot flatten polygon " +
                                     std::to_string(polygon(topo.m, island.faces[0])) + " without folding");
        else {
            unwrap_node(node.first, out);
            unwrap_node(node.second, out);
        }
    }
};
} // namespace

template <class Job>
static void parallel(const Topology &topo, const Groups &g, int threads, size_t jobs, Job task) {
    size_t count =
        std::min<size_t>(jobs, threads ? threads : std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
    std::atomic_size_t next{0};
    std::mutex lock;
    std::exception_ptr error;
    auto run = [&] {
        try {
            Worker worker(topo, g);
            for (;;) {
                size_t i = next.fetch_add(1);
                if (i >= jobs)
                    break;
                task(worker, i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            if (!error)
                error = std::current_exception();
            next.store(jobs);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(count);
    try {
        for (size_t i = 1; i < count; ++i)
            pool.emplace_back(run);
    } catch (...) {
        for (auto &worker : pool)
            worker.join();
        throw;
    }
    run();
    for (auto &worker : pool)
        worker.join();
    if (error)
        std::rethrow_exception(error);
}

struct Border {
    double length = 0, bend = 0;
    bool fixed = false;
};

// Initial groups are conservative. Try reconnecting short fragments, but
// require every union to pass a new flattening and injectivity check.
static void stitch(const Topology &topo, const Groups &g, int threads, std::vector<Island> &islands) {
    if (islands.size() <= 12)
        return;
    const auto &m = topo.m;
    std::vector<Id> owner(m.triangles.size());
    std::vector<Position> normals(islands.size());
    std::vector<double> perimeter(islands.size());
    for (Id i = 0; i < islands.size(); ++i)
        for (auto f : islands[i].faces) {
            owner[f] = i;
            normals[i] = normals[i] + topo.normals[f] * topo.area[f];
        }
    std::vector<Edge> cuts = m.cuts;
    for (auto &c : cuts)
        c = edge(c[0], c[1]);
    std::sort(cuts.begin(), cuts.end());
    std::map<Edge, Border> borders;
    for (auto s : topo.sides) {
        Id h = topo.twin[3 * s.t + s.k], a = owner[s.t];
        if (h == none)
            continue;
        Id t = h / 3, b = owner[t];
        if (a >= b)
            continue;
        auto &border = borders[{a, b}];
        double length = norm(m.positions[s.key[0]] - m.positions[s.key[1]]);
        perimeter[a] += length;
        perimeter[b] += length;
        border.length += length;
        double d = dot(topo.normals[s.t], topo.normals[t]);
        border.bend += length * (1. - d);
        border.fixed |= std::binary_search(cuts.begin(), cuts.end(), s.key) ||
                        (!m.materials.empty() && m.materials[s.t] != m.materials[t]) || std::abs(d) < 1.e-6 ||
                        d < std::cos((g.profile.sharp <= 42 ? g.profile.sharp : 105.) * 0.017453292519943295);
    }
    std::vector<Id> parent(islands.size());
    std::iota(parent.begin(), parent.end(), 0);
    for (int pass = 0; pass < 6; ++pass) {
        std::vector<std::pair<double, Edge>> candidates;
        for (auto &[key, v] : borders) {
            auto [i, j] = key;
            auto &a = islands[i];
            auto &b = islands[j];
            if (v.fixed || a.faces.size() + b.faces.size() > 8000)
                continue;
            double dot_ab = dot(unit(normals[i]), unit(normals[j]));
            double loss = 1. - norm(normals[i] + normals[j]) / (a.area + b.area);
            bool tiny = std::min(a.faces.size(), b.faces.size()) < 24;
            if (loss > g.profile.spread * 1.35 || dot_ab < (tiny ? -0.25 : 0.62))
                continue;
            double shared = v.length / std::min(perimeter[i], perimeter[j]);
            if (!tiny && (shared < 0.13 || v.bend / v.length > 0.38))
                continue;
            double cost = (0.12 + 0.38 * (1. - dot_ab) + v.bend / v.length) / (0.02 + shared);
            candidates.push_back({cost, key});
        }
        if (candidates.empty())
            break;
        std::sort(candidates.begin(), candidates.end());
        std::vector<Edge> pairs;
        std::vector<bool> taken(islands.size());
        for (auto &item : candidates) {
            auto [i, j] = item.second;
            if (taken[i] || taken[j])
                continue;
            taken[i] = taken[j] = true;
            pairs.push_back(item.second);
        }
        std::vector<Island> combined(pairs.size());
        parallel(topo, g, threads, pairs.size(), [&](Worker &worker, size_t k) {
            auto [i, j] = pairs[k];
            const auto &a = islands[i], &b = islands[j];
            Island candidate;
            candidate.area = a.area + b.area;
            candidate.faces = a.faces;
            candidate.faces.insert(candidate.faces.end(), b.faces.begin(), b.faces.end());
            if (worker.flatten_faces(candidate, normals[i] + normals[j]))
                combined[k] = std::move(candidate);
        });
        for (size_t k = 0; k < pairs.size(); ++k) {
            auto [i, j] = pairs[k];
            if (combined[k].faces.empty()) {
                borders.at(pairs[k]).fixed = true;
                continue;
            }
            islands[i] = std::move(combined[k]);
            islands[j] = {};
            parent[j] = i;
            normals[i] = normals[i] + normals[j];
            perimeter[i] += perimeter[j] - 2 * borders.at(pairs[k]).length;
        }
        std::map<Edge, Border> next;
        for (auto &[key, b] : borders) {
            Id i = parent[key[0]], j = parent[key[1]];
            if (i == j)
                continue;
            auto &d = next[edge(i, j)];
            d.length += b.length;
            d.bend += b.bend;
            d.fixed |= b.fixed;
        }
        borders.swap(next);
    }
    islands.erase(std::remove_if(islands.begin(), islands.end(), [](auto &v) { return v.faces.empty(); }),
                  islands.end());
}

// Shorten sawtooth seams on triangulated scans. An ear can be moved to
// the opposite chart only if both adjoining edges already agree on its UV
// coordinates. This changes neither the mesh nor either interior mapping.
static void smooth(const Topology &topo, const Groups &groups, std::vector<Island> &islands) {
    if (islands.size() < 3 || topo.m.triangles.size() < 600)
        return;
    const Mesh &m = topo.m;
    std::vector<Edge> cuts = m.cuts;
    for (auto &c : cuts)
        c = edge(c[0], c[1]);
    std::sort(cuts.begin(), cuts.end());
    std::vector<Id> owner(m.triangles.size());
    std::vector<Corners> uv(owner.size());
    for (Id i = 0; i < islands.size(); ++i)
        for (size_t k = 0; k < islands[i].faces.size(); ++k) {
            auto t = islands[i].faces[k];
            owner[t] = i;
            uv[t] = islands[i].uv[k];
        }
    auto alternate = owner;
    auto coords = uv;
    for (int pass = 0; pass < 6; ++pass) {
        size_t moved = 0;
        for (Id f = 0; f < owner.size(); ++f) {
            Id here = alternate[f];
            Id opp[3];
            bool eligible = true;
            for (int k = 0; k < 3; ++k) {
                Id h = topo.twin[3 * f + k];
                if (h == none || polygon(m, h / 3) == polygon(m, f)) {
                    eligible = false;
                    break;
                }
                opp[k] = alternate[h / 3];
            }
            if (!eligible)
                continue;
            for (int k = 0; k < 3; ++k) {
                int j = (k + 1) % 3, l = (k + 2) % 3;
                if (opp[k] != here || opp[j] != opp[l] || opp[j] == here)
                    continue;
                auto tri = m.triangles[f];
                auto cost = [&](int side) {
                    Id neighbor = topo.twin[3 * f + side] / 3;
                    Id a = tri[side], b = tri[(side + 1) % 3];
                    if (std::binary_search(cuts.begin(), cuts.end(), edge(a, b)) ||
                        (!m.materials.empty() && m.materials[f] != m.materials[neighbor]))
                        return 0.;
                    double d = dot(topo.normals[f], topo.normals[neighbor]);
                    if (d < std::cos(groups.profile.sharp * 0.017453292519943295))
                        return 0.;
                    return norm(m.positions[a] - m.positions[b]) / (1. + 8. * (1. - d));
                };
                double left = cost(j), right = cost(l);
                if (left <= 0 || right <= 0 || cost(k) > 0.97 * (left + right))
                    continue;
                auto h = topo.twin[3 * f + j], q = topo.twin[3 * f + l];
                if (norm(coords[h / 3][h % 3] - coords[q / 3][(q % 3 + 1) % 3]) > 1e-12)
                    continue;
                Corners c;
                c[j] = coords[h / 3][(h % 3 + 1) % 3];
                c[l] = coords[h / 3][h % 3];
                c[k] = coords[q / 3][q % 3];
                double ratio = 0.5 * cross(c[1] - c[0], c[2] - c[0]) / topo.area[f];
                if (ratio < 0.44 || ratio > 2.25 ||
                    distortion(m, f, c) > std::min(1.7, groups.profile.stretch))
                    continue;
                alternate[f] = opp[j];
                coords[f] = c;
                ++moved;
                break;
            }
        }
        if (!moved)
            break;
    }
    std::vector<Island> next(islands.size());
    for (Id f = 0; f < owner.size(); ++f) {
        auto &dst = next[alternate[f]];
        dst.faces.push_back(f);
        dst.uv.push_back(coords[f]);
        dst.area += topo.area[f];
    }
    // Revert all edited charts if a new boundary intersects an existing one.
    for (const auto &part : next) {
        std::vector<Edge> pairs;
        if (part.faces.empty() || intersecting(part.uv, pairs, 1))
            return;
    }
    islands.swap(next);
}

// Some scans have very small patches separated by folds or handles. Try
// unfolding each across one common edge, keeping all other cuts open.
// A similarity fit preserves angles. Reject scale changes and collisions.
void attach(const Topology &topo, Profile profile, std::vector<Island> &islands) {
    if (islands.size() < 16 || profile.sharp < 45.)
        return;
    const auto &m = topo.m;
    std::vector<Edge> cuts = m.cuts;
    for (auto &c : cuts)
        c = edge(c[0], c[1]);
    std::sort(cuts.begin(), cuts.end());
    std::vector<Id> owner(m.triangles.size()), offset(owner.size()), order;
    for (Id i = 0; i < islands.size(); ++i) {
        auto &a = islands[i];
        for (Id j = 0; j < a.faces.size(); ++j) {
            owner[a.faces[j]] = i;
            offset[a.faces[j]] = j;
        }
        if (a.faces.size() <= 16)
            order.push_back(i);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](Id i, Id j) { return islands[i].area < islands[j].area; });
    for (Id i : order) {
        auto &a = islands[i];
        if (a.faces.empty() || a.faces.size() > 16)
            continue;
        std::vector<std::pair<double, Id>> candidates;
        std::vector<Id> blocked;
        for (auto f : a.faces)
            for (Id k = 0; k < 3; ++k) {
                Id h = topo.twin[3 * f + k];
                if (h == none)
                    continue;
                Id t = h / 3, dst = owner[t];
                if (dst == i)
                    continue;
                auto e = edge(m.triangles[f][k], m.triangles[f][(k + 1) % 3]);
                if (std::binary_search(cuts.begin(), cuts.end(), e) ||
                    (!m.materials.empty() && m.materials[f] != m.materials[t])) {
                    blocked.push_back(dst);
                    continue;
                }
                double d = dot(topo.normals[f], topo.normals[t]);
                if (d < -0.75 || std::abs(d) < 1e-6)
                    continue;
                double length = norm(m.positions[e[1]] - m.positions[e[0]]);
                double score = (1.1 - d) / length;
                candidates.push_back({score, 3 * f + k});
            }
        std::sort(candidates.begin(), candidates.end());
        for (auto [score, h] : candidates) {
            Id opp = topo.twin[h], dst = owner[opp / 3];
            if (std::find(blocked.begin(), blocked.end(), dst) != blocked.end())
                continue;
            auto &b = islands[dst];
            if (b.area < a.area * 0.9)
                continue;
            const auto &old = a.uv[offset[h / 3]];
            const auto &ref = b.uv[offset[opp / 3]];
            Point p = old[h % 3], q = old[(h % 3 + 1) % 3];
            Point u = ref[(opp % 3 + 1) % 3], v = ref[opp % 3];
            Point from = q - p, to = v - u;
            double l2 = dot(from, from);
            if (dot(to, to) < 0.64 * l2 || dot(to, to) > 1.44 * l2)
                continue;
            double c = dot(from, to) / l2, s = cross(from, to) / l2;
            auto moved = a.uv;
            bool safe = true;
            for (size_t t = 0; t < moved.size(); ++t) {
                auto &tri = moved[t];
                for (auto &x : tri) {
                    Point r = x - p;
                    if (r.x == 0 && r.y == 0)
                        x = u;
                    else if (x.x == q.x && x.y == q.y)
                        x = v;
                    else
                        x = u + Point{c * r.x - s * r.y, s * r.x + c * r.y};
                }
                double ratio = 0.5 * cross(tri[1] - tri[0], tri[2] - tri[0]) / topo.area[a.faces[t]];
                if (ratio < 0.25 || ratio > 4.) {
                    safe = false;
                    break;
                }
                Bounds box;
                for (auto x : tri)
                    box.add(x);
                for (const auto &other : b.uv) {
                    Bounds test;
                    for (auto x : other)
                        test.add(x);
                    if (!box.distance2(test) && overlap(tri, other)) {
                        safe = false;
                        break;
                    }
                }
                if (!safe)
                    break;
            }
            if (!safe)
                continue;
            for (auto f : a.faces) {
                owner[f] = dst;
                offset[f] = Id(b.faces.size());
                b.faces.push_back(f);
            }
            b.uv.insert(b.uv.end(), moved.begin(), moved.end());
            b.area += a.area;
            a = {};
            break;
        }
    }
    islands.erase(std::remove_if(islands.begin(), islands.end(), [](auto &v) { return v.faces.empty(); }),
                  islands.end());
}

void solve_sheets(const Topology &topo, Profile profile, int threads, std::vector<Island> &parts,
                  bool segmented) {
    Groups g;
    g.profile = profile;
    parallel(topo, g, threads, parts.size(), [&](Worker &worker, size_t i) {
        Position sum{};
        for (Id f : parts[i].faces)
            sum = sum + topo.normals[f] * topo.area[f];
        if (!worker.flatten_faces(parts[i], sum, true, segmented))
            parts[i] = {};
    });
}

std::vector<Island> flatten(const Topology &topo, const Groups &g, int threads) {
    auto roots = g.roots;
    std::stable_sort(roots.begin(), roots.end(),
                     [&](Id a, Id b) { return g.nodes[a].count > g.nodes[b].count; });
    std::vector<std::vector<Island>> buckets(roots.size());
    parallel(topo, g, threads, roots.size(),
             [&](Worker &worker, size_t i) { worker.unwrap_node(roots[i], buckets[i]); });
    std::vector<Island> islands;
    for (auto &bucket : buckets)
        for (auto &i : bucket)
            islands.push_back(std::move(i));
    stitch(topo, g, threads, islands);
    smooth(topo, g, islands);
    attach(topo, g.profile, islands);
    return islands;
}
} // namespace remi_uv
