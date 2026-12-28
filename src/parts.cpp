#include "internal.h"
#include <Eigen/Eigenvalues>
#include <queue>

namespace remi_uv {
namespace {

// Dinic min-cut on the face graph within a band around a proposed join.
struct Network {
    struct Arc {
        Id to, reverse;
        double residual;
    };
    std::vector<std::vector<Arc>> arcs;
    std::vector<Id> depth, next;
    explicit Network(Id n) : arcs(n), depth(n), next(n) {}
    void join(Id a, Id b, double c, double d) {
        auto h = arcs[a].size();
        arcs[a].push_back({b, Id(arcs[b].size()), c});
        arcs[b].push_back({a, Id(h), d});
    }
    bool bfs(Id src, Id sink) {
        std::fill(depth.begin(), depth.end(), none);
        depth[src] = 0;
        std::vector<Id> queue{src};
        for (size_t i = 0; i < queue.size(); ++i)
            for (auto e : arcs[queue[i]])
                if (e.residual > 1e-14 && depth[e.to] == none) {
                    depth[e.to] = depth[queue[i]] + 1;
                    queue.push_back(e.to);
                }
        return depth[sink] != none;
    }
    // Walk the level graph iteratively. A long narrow strap may have a
    // path much deeper than the available C++ call stack.
    void cut(Id src, Id sink) {
        std::vector<Id> path;
        while (bfs(src, sink)) {
            std::fill(next.begin(), next.end(), 0);
            path.push_back(src);
            while (!path.empty()) {
                Id u = path.back();
                if (u == sink) {
                    double flow = INFINITY;
                    path.pop_back();
                    for (Id a : path)
                        flow = std::min(flow, arcs[a][next[a]].residual);
                    for (Id a : path) {
                        auto &e = arcs[a][next[a]];
                        e.residual -= flow;
                        arcs[e.to][e.reverse].residual += flow;
                    }
                    path.resize(1);
                    continue;
                }
                auto &i = next[u];
                while (i < arcs[u].size()) {
                    auto &e = arcs[u][i];
                    if (e.residual > 1e-14 && depth[e.to] == depth[u] + 1)
                        break;
                    ++i;
                }
                if (i == arcs[u].size()) {
                    depth[u] = none;
                    path.pop_back();
                } else
                    path.push_back(arcs[u][i].to);
            }
        }
    }
};

struct Cues {
    const Topology &topo;
    const Mesh &m;
    Id n;
    std::vector<double> light, valley, height;
    std::vector<Position> center;
    explicit Cues(const Topology &t)
        : topo(t), m(t.m), n(m.triangles.size()), light(n), valley(n), height(n), center(n) {
        for (Id f = 0; f < n; f++) {
            auto [a, b, c] = m.triangles[f];
            center[f] = (m.positions[a] + m.positions[b] + m.positions[c]) * (1. / 3.);
        }
    }

    void smooth(std::vector<double> &v, int steps) {
        std::vector<double> tmp(n);
        for (int i = 0; i < steps; i++) {
            for (Id f = 0; f < n; f++) {
                double sum = 0;
                for (Id k = 0; k < 3; ++k) {
                    Id h = topo.twin[3 * f + k];
                    if (h != none)
                        sum += v[h / 3] - v[f];
                }
                tmp[f] = v[f] + sum / 6.;
            }
            v.swap(tmp);
        }
    }
    // Estimate exposure using a spherical Fibonacci set of orthographic
    // views. Normalize projected area after diffusion so subpixel triangles
    // share evidence with neighbors on their surface, even on thin straps.
    bool visibility() {
        constexpr int W = 384, views = 32;
        std::vector<Position> q(m.positions.size());
        std::vector<double> zbuf(W * W);
        std::vector<Id> face(W * W);
        Position mid{};
        for (auto p : center)
            mid = mid + p;
        mid = mid * (1. / n);
        double radius = 0;
        for (auto tri : m.triangles)
            for (auto i : tri)
                radius = std::max(radius, norm(m.positions[i] - mid));
        if (!(radius > 0. && std::isfinite(radius)))
            return false;
        double scale = (W * .49) / radius;
        if (!std::isfinite(scale))
            return false;
        // Bound work for a stack of very large or extremely thin faces.
        int64_t budget = int64_t(views) * (32LL * n + 8LL * W * W);
        for (int i = 0; i < views; ++i) {
            double z = 2. * (i + .5) / views - 1., r = std::sqrt(1. - z * z), phi = 2.399963229728653 * i;
            Position dz = {r * std::cos(phi), r * std::sin(phi), z};
            auto dx = unit(cross(dz, {0, 0, 1})), dy = cross(dz, dx);
            for (Id j = 0; j < q.size(); ++j) {
                auto p = (m.positions[j] - mid) * scale;
                q[j] = {dot(p, dx) + W * .5, dot(p, dy) + W * .5, dot(p, dz)};
            }
            std::fill(zbuf.begin(), zbuf.end(), -INFINITY);
            std::fill(face.begin(), face.end(), none);
            for (Id f = 0; f < n; ++f) {
                auto [i0, i1, i2] = m.triangles[f];
                auto a = q[i0], b = q[i1], c = q[i2];
                auto u = b - a, v = c - a;
                double det = u.x * v.y - v.x * u.y;
                if (det <= 1e-10)
                    continue;
                int x0 = int(std::max(0., std::ceil(std::min({a.x, b.x, c.x}))));
                int x1 = int(std::min(W - 1., std::max({a.x, b.x, c.x})));
                int y0 = int(std::max(0., std::ceil(std::min({a.y, b.y, c.y}))));
                int y1 = int(std::min(W - 1., std::max({a.y, b.y, c.y})));
                if (x0 > x1 || y0 > y1)
                    continue;
                budget -= int64_t(x1 - x0 + 1) * (y1 - y0 + 1);
                if (budget < 0)
                    return false;
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x) {
                        double s = (x - a.x) * v.y - (y - a.y) * v.x, t = u.x * (y - a.y) - u.y * (x - a.x);
                        if (s < 0 || t < 0 || s + t > det)
                            continue;
                        double d = a.z + (s * u.z + t * v.z) / det;
                        int j = y * W + x;
                        if (d > zbuf[j]) {
                            zbuf[j] = d;
                            face[j] = f;
                        }
                    }
            }
            for (Id f : face)
                if (f != none)
                    light[f] += 1.;
        }
        auto predicted = topo.area;
        smooth(predicted, 12);
        smooth(light, 12);
        for (Id f = 0; f < n; ++f)
            light[f] = std::min(1., light[f] * 4. / (views * predicted[f] * scale * scale));
        return true;
    }

    void curvature() {
        // Signed distance to a smoothed neighborhood measured in local edge lengths.
        auto p = m.positions, tmp = p;
        std::vector<double> lengths(p.size());
        std::vector<Id> count(p.size());
        for (auto tri : m.triangles)
            for (int k = 0; k < 3; ++k) {
                Id i = tri[k], j = tri[(k + 1) % 3];
                lengths[i] += norm(p[i] - p[j]);
                count[i]++;
            }
        for (int it = 0; it < 10; ++it) {
            std::fill(tmp.begin(), tmp.end(), Position{});
            for (auto tri : m.triangles)
                for (int k = 0; k < 3; ++k) {
                    Id i = tri[k], j = tri[(k + 1) % 3];
                    tmp[i] = tmp[i] + (p[j] - p[i]);
                }
            for (Id i = 0; i < p.size(); i++)
                if (count[i])
                    p[i] = p[i] + tmp[i] * (.5 / count[i]);
        }
        for (Id f = 0; f < n; f++) {
            Position sum{};
            double size = 0;
            for (Id i : m.triangles[f]) {
                sum = sum + (p[i] - m.positions[i]);
                size += lengths[i] / count[i];
            }
            valley[f] = dot(sum, topo.normals[f]) / size;
        }
        smooth(valley, 4);
        for (Id f = 0; f < n; f++)
            height[f] = light[f] / (1. + 10. * std::max(0., valley[f]));
        smooth(height, 16);
    }
    // Exposed convex patches are seeds. Grow them along the mesh, making
    // recessed and occluded crossings expensive. Leave deep interiors for
    // the local solver. Their geometry can overlap the exterior in every view.
    std::vector<Id> watershed() {
        std::vector<Id> labels(n, none);
        constexpr double cutoff = .89;
        Id id = 0;
        std::vector<Id> skip;
        for (Id i = 0; i < n; ++i) {
            if (labels[i] != none || height[i] < cutoff)
                continue;
            std::vector<Id> q{i};
            labels[i] = id;
            for (size_t j = 0; j < q.size(); ++j)
                for (int k = 0; k < 3; ++k) {
                    Id h = topo.twin[3 * q[j] + k], b = h / 3;
                    if (h != none && labels[b] == none && height[b] >= cutoff) {
                        labels[b] = id;
                        q.push_back(b);
                    }
                }
            if (q.size() < std::clamp<Id>(n / 1200, 40, 180))
                skip.insert(skip.end(), q.begin(), q.end());
            else
                ++id;
        }
        for (auto f : skip)
            labels[f] = none;
        std::priority_queue<std::pair<double, Id>> todo;
        std::vector<double> dist(n, INFINITY);
        for (Id f = 0; f < n; f++)
            if (labels[f] != none) {
                dist[f] = 0;
                for (Id k = 0; k < 3; ++k) {
                    Id b = topo.twin[3 * f + k];
                    if (b != none && labels[b / 3] == none) {
                        todo.push({0, f});
                        break;
                    }
                }
            }
        while (!todo.empty()) {
            auto [v, f] = todo.top();
            todo.pop();
            if (-v > dist[f])
                continue;
            for (Id k = 0; k < 3; k++) {
                Id h = topo.twin[3 * f + k], b = h / 3;
                if (h == none || light[b] < .10)
                    continue;
                double score = .03 + std::min(height[f], height[b]);
                double d = dist[f] + norm(center[b] - center[f]) / (score * score);
                if (d < dist[b]) {
                    labels[b] = labels[f];
                    dist[b] = d;
                    todo.push({-d, b});
                }
            }
        }
        return labels;
    }
    // Alpha expansion in a narrow band. Every move compares the full cut
    // cost of relabelling a connected set of faces, not just individual ears.
    void refine(std::vector<Id> &labels, Id count) {
        constexpr double penalty = .12;
        constexpr int radius = 10;
        std::vector<Id> index(n, none), depth(n, 0);
        std::vector<double> cost(3 * n);
        for (Id f = 0; f < n; f++)
            for (int k = 0; k < 3; ++k) {
                Id h = topo.twin[3 * f + k], b = h / 3;
                if (h == none)
                    continue;
                auto tri = m.triangles[f];
                auto dir = m.positions[tri[(k + 1) % 3]] - m.positions[tri[k]];
                double bend = 1. - dot(topo.normals[f], topo.normals[b]);
                double signedBend = dot(cross(topo.normals[f], topo.normals[b]), dir);
                double shade = .5 * (light[f] + light[b]);
                double dip = std::max(0., (valley[f] + valley[b]) * .5);
                cost[3 * f + k] =
                    norm(dir) * (.06 + shade * shade) / (1. + bend * (signedBend < 0. ? 6. : 1.) + 10. * dip);
            }
        auto orig = labels;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::vector<Id>> boundary(count + 1);
            for (Id f = 0; f < n; ++f)
                if (labels[f])
                    for (int k = 0; k < 3; k++) {
                        Id h = topo.twin[3 * f + k], g = h / 3;
                        if (h != none && labels[g] && labels[f] != labels[g])
                            boundary[labels[f]].push_back(g);
                    }
            for (Id alpha = 1; alpha <= count; ++alpha) {
                std::vector<Id> band;
                auto add = [&](Id f, Id d) {
                    if (!labels[f] || labels[f] == alpha || index[f] != none)
                        return;
                    index[f] = band.size();
                    depth[f] = d;
                    band.push_back(f);
                };
                for (auto f : boundary[alpha])
                    add(f, 1);
                for (size_t i = 0; i < band.size(); ++i) {
                    Id f = band[i];
                    if (depth[f] >= radius)
                        continue;
                    for (int k = 0; k < 3; k++) {
                        Id h = topo.twin[3 * f + k];
                        if (h != none)
                            add(h / 3, depth[f] + 1);
                    }
                }
                if (band.empty())
                    continue;
                Id src = band.size(), sink = src + 1;
                Network net(src + 2);
                for (Id f : band) {
                    double keep = 0, change = penalty * std::sqrt(topo.area[f]) * (.15 + light[f]);
                    if (orig[f] == alpha)
                        change = 0;
                    for (int k = 0; k < 3; ++k) {
                        Id h = topo.twin[3 * f + k], g = h / 3;
                        if (h == none || !labels[g])
                            continue;
                        double c = cost[3 * f + k];
                        if (index[g] == none) {
                            if (labels[f] != labels[g])
                                keep += c;
                            if (alpha != labels[g])
                                change += c;
                        } else {
                            // A disagreement already costs c. Split that
                            // cost between keeping both endpoints and the
                            // residual edge if only one changes.
                            if (labels[f] != labels[g]) {
                                c *= .5;
                                keep += c;
                            }
                            if (f < g)
                                net.join(index[f], index[g], c, c);
                        }
                    }
                    if (change > keep)
                        net.join(index[f], sink, change - keep, 0.);
                    if (keep > change)
                        net.join(src, index[f], keep - change, 0.);
                }
                net.cut(src, sink);
                for (Id f : band) {
                    if (net.depth[index[f]] != none)
                        labels[f] = alpha;
                    index[f] = none;
                }
            }
        }
    }

    void keep_polygons(std::vector<Id> &labels) const {
        if (m.polygons.empty())
            return;
        std::unordered_map<Id, Id> largest;
        for (Id f = 0; f < n; ++f) {
            auto [it, first] = largest.emplace(m.polygons[f], f);
            if (!first && topo.area[f] > topo.area[it->second])
                it->second = f;
        }
        for (Id f = 0; f < n; ++f)
            labels[f] = labels[largest.at(m.polygons[f])];
    }

    std::vector<Island> rebuild(std::vector<Island> &parts) {
        std::vector<Id> labels(n, 0);
        for (Id j = 0; j < parts.size(); ++j)
            for (auto f : parts[j].faces)
                labels[f] = j + 1;
        refine(labels, parts.size());
        keep_polygons(labels);
        std::vector<Island> out;
        for (Id f = 0; f < n; ++f)
            if (labels[f]) {
                Id label = labels[f];
                labels[f] = 0;
                Island r;
                r.faces.push_back(f);
                for (size_t j = 0; j < r.faces.size(); ++j) {
                    Id a = r.faces[j];
                    r.area += topo.area[a];
                    for (int k = 0; k < 3; ++k) {
                        Id h = topo.twin[3 * a + k], b = h / 3;
                        if (h != none && labels[b] == label &&
                            (m.materials.empty() || m.materials[b] == m.materials[a])) {
                            labels[b] = 0;
                            r.faces.push_back(b);
                        }
                    }
                }
                if (r.faces.size() >= 60)
                    out.push_back(std::move(r));
            }
        return out;
    }

    void merge(std::vector<Id> &labels) {
        // Remove uncertain boundaries crossing smooth exposed patches.
        struct Border {
            double weak = 0, len = 0;
        };
        std::map<Edge, Border> borders;
        Id count = *std::max_element(labels.begin(), labels.end()) + 1;
        std::vector<Id> parent(count);
        std::iota(parent.begin(), parent.end(), 0);
        std::vector<double> perimeter(count);
        for (Id f = 0; f < n; ++f)
            if (labels[f])
                for (int k = 0; k < 3; k++) {
                    Id h = topo.twin[3 * f + k], g = h / 3;
                    if (h == none || labels[g] == labels[f])
                        continue;
                    auto tri = m.triangles[f];
                    double d = norm(m.positions[tri[k]] - m.positions[tri[(k + 1) % 3]]);
                    perimeter[labels[f]] += d;
                    if (!labels[g] || labels[f] < labels[g])
                        continue;
                    auto &b = borders[edge(labels[f], labels[g])];
                    b.len += d;
                    b.weak += d * .5 * (height[f] + height[g]);
                }
        auto root = [&](Id f) {
            while (f != parent[f])
                f = parent[f];
            return f;
        };
        for (auto &[key, b] : borders) {
            auto [i, j] = key;
            if (b.weak / b.len >= .61 && b.len > .18 * std::min(perimeter[i], perimeter[j]))
                parent[root(j)] = root(i);
        }
        for (auto &id : labels)
            id = root(id);
    }
    // Long central parts often have a row of appendages on each side.
    // Infer a section plane from their radial spread about the long axis.
    Eigen::Vector3d section(const std::vector<Island> &todo) const {
        if (todo.size() < 4)
            return Eigen::Vector3d::Zero();
        // Nearby disconnected objects are not attachments.
        std::vector<bool> sameShell(n);
        Id seed = todo.front().faces.front();
        std::vector<Id> queue{seed};
        sameShell[seed] = true;
        for (size_t j = 0; j < queue.size(); ++j)
            for (int k = 0; k < 3; ++k) {
                Id h = topo.twin[3 * queue[j] + k];
                if (h != none && !sameShell[h / 3]) {
                    sameShell[h / 3] = true;
                    queue.push_back(h / 3);
                }
            }
        std::vector<Eigen::Vector3d> means;
        std::vector<double> areas;
        Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
        auto origin = center[todo.front().faces[0]];
        for (auto &part : todo) {
            if (!sameShell[part.faces.front()])
                continue;
            double area = 0;
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            for (auto f : part.faces) {
                auto p = center[f] - origin;
                Eigen::Vector3d x(p.x, p.y, p.z);
                area += topo.area[f];
                mean += topo.area[f] * x;
                if (means.empty())
                    inertia += topo.area[f] * x * x.transpose();
            }
            means.push_back(mean / area);
            areas.push_back(area);
        }
        if (means.size() < 4)
            return Eigen::Vector3d::Zero();
        inertia = inertia / areas[0] - means[0] * means[0].transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> shape(inertia);
        if (shape.info() != Eigen::Success || shape.eigenvalues()[2] < 3 * shape.eigenvalues()[1])
            return Eigen::Vector3d::Zero();
        Eigen::Vector3d axis = shape.eigenvectors().col(2);
        Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
        Eigen::Vector3d offset = Eigen::Vector3d::Zero();
        for (size_t j = 1; j < means.size(); ++j) {
            Eigen::Vector3d r = means[j] - means[0];
            r -= axis.dot(r) * axis;
            offset += r * areas[j];
            spread += areas[j] * r * r.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> radial(spread);
        if (radial.info() != Eigen::Success || radial.eigenvalues()[1] <= .1 * radial.eigenvalues()[2])
            return Eigen::Vector3d::Zero();
        Eigen::Vector3d dir = radial.eigenvectors().col(1);
        if (dir.dot(offset) < 0.)
            dir = -dir;
        return (dir + offset.normalized()).normalized();
    }
    // A detected part may still wrap all the way around. Split those
    // regions by normal variation within the part, then recut the borders.
    std::vector<Island> partition(std::vector<Id> &part_ids) {
        auto labels = part_ids;
        std::vector<Id> owner(n, none);
        std::vector<double> field(n), temp(n);
        std::vector<Island> out;
        auto collect = [&](Id f, Id group, bool split) {
            std::vector<Id> q{f};
            owner[f] = 0;
            for (size_t i = 0; i < q.size(); ++i)
                for (int k = 0; k < 3; ++k) {
                    Id h = topo.twin[3 * q[i] + k], b = h / 3;
                    if (h == none || labels[b] != group || owner[b] != none)
                        continue;
                    if (split && (field[b] > 0) != (field[f] > 0))
                        continue;
                    owner[b] = 0;
                    q.push_back(b);
                }
            return q;
        };
        std::vector<Island> todo;
        for (Id f = 0; f < n; ++f)
            if (labels[f] && owner[f] == none) {
                auto block = collect(f, labels[f], false);
                if (block.size() < 100)
                    continue;
                todo.push_back({std::move(block), {}, 0.});
            }
        std::stable_sort(todo.begin(), todo.end(),
                         [](auto &a, auto &b) { return a.faces.size() > b.faces.size(); });
        if (todo.size() < 2)
            return {};
        std::fill(part_ids.begin(), part_ids.end(), 0);
        for (Id i = 0; i < todo.size(); ++i)
            for (Id f : todo[i].faces)
                part_ids[f] = i + 1;
        auto primary = section(todo);
        Id partId = n;
        for (size_t j = 0; j < todo.size(); ++j) {
            auto faces = std::move(todo[j].faces);
            double area = 0;
            Eigen::Matrix3d tensor = Eigen::Matrix3d::Zero();
            Eigen::Vector3d mu = Eigen::Vector3d::Zero();
            for (auto f : faces) {
                auto p = topo.normals[f];
                Eigen::Vector3d v(p.x, p.y, p.z);
                area += topo.area[f];
                mu += topo.area[f] * v;
                tensor += topo.area[f] * v * v.transpose();
            }
            mu /= area;
            double spread = 1. - mu.norm();
            if (spread < .52 || faces.size() < 300) {
                out.push_back({std::move(faces), {}, area});
                continue;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(tensor / area - mu * mu.transpose());
            if (eig.info() != Eigen::Success)
                continue;
            Eigen::Vector3d dir = eig.eigenvectors().col(2);
            if (j == 0 && primary.norm() > .5)
                dir = primary;

            for (auto f : faces) {
                owner[f] = none;
                labels[f] = partId;
                field[f] = dot(topo.normals[f], {dir.x(), dir.y(), dir.z()}) - dir.dot(mu) * .7;
            }
            for (int it = 0; it < 18; ++it) {
                for (auto f : faces) {
                    double x = field[f];
                    for (Id k = 0; k < 3; k++) {
                        Id h = topo.twin[3 * f + k];
                        if (h != none && labels[h / 3] == partId)
                            x += (field[h / 3] - field[f]) / 6.;
                    }
                    temp[f] = x;
                }
                for (auto f : faces)
                    field[f] = temp[f];
            }
            for (auto f : faces)
                if (owner[f] == none) {
                    auto block = collect(f, partId, true);
                    if (block.size() >= 100 && block.size() < .98 * faces.size())
                        todo.push_back({std::move(block), {}, 0.});
                }
            partId++;
        }
        return out;
    }
};
} // namespace
std::vector<Island> find_parts(const Topology &topo, std::vector<Id> &part_ids) {
    if (topo.area.size() < 4000 || std::find(topo.twin.begin(), topo.twin.end(), none) != topo.twin.end())
        return {};
    Cues c(topo);
    if (!c.visibility())
        return {};
    c.curvature();
    auto ids = c.watershed();
    for (auto &id : ids)
        id = id == none ? 0 : id + 1;
    Id seeds = *std::max_element(ids.begin(), ids.end());
    if (seeds < 2)
        return {};
    c.refine(ids, seeds);
    c.merge(ids);
    c.keep_polygons(ids);
    auto panels = c.partition(ids);
    if (panels.empty())
        return {};
    auto result = c.rebuild(panels);
    if (!result.empty())
        part_ids = std::move(ids);
    return result;
}
} // namespace remi_uv
