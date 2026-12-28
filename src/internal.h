#pragma once
#include "geometry.h"
#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace remi_uv {
constexpr Id none = UINT32_MAX;
inline double dot(Position a, Position b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Position cross(Position a, Position b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class T> inline double norm(T p) {
    return std::sqrt(dot(p, p));
}
inline Position unit(Position v) {
    double l = norm(v);
    return l > 0 ? v * (1. / l) : Position{};
}
inline Edge edge(Id a, Id b) {
    return a < b ? Edge{a, b} : Edge{b, a};
}
inline Id polygon(const Mesh &m, Id f) {
    return m.polygons.empty() ? f : m.polygons[f];
}
struct Side {
    Edge key;
    Id t, k;
};
struct Topology {
    const Mesh &m;
    std::vector<Side> sides;
    std::vector<Id> twin;
    std::vector<Position> normals;
    std::vector<double> area;
    bool irregular = false;
    explicit Topology(const Mesh &mesh);
};

struct Node {
    Position normal;
    double area = 0, perimeter = 0;
    Id first = none, second = none, count = 1;
};
struct Profile {
    double sharp, spread, stretch;
};
struct Groups {
    std::vector<Node> nodes;
    std::vector<Id> roots;
    Profile profile;
};
Groups group(const Topology &, const Options &, Id);
struct Island {
    std::vector<Id> faces;
    std::vector<Corners> uv;
    double area = 0;
};
std::vector<Island> find_parts(const Topology &, std::vector<Id> &part_ids);
std::vector<Island> surface_charts(const Topology &, const Options &, Profile, std::vector<Id> &part_ids);
void solve_sheets(const Topology &, Profile, int threads, std::vector<Island> &, bool parts);
void attach(const Topology &, Profile, std::vector<Island> &);
std::vector<Island> flatten(const Topology &, const Groups &, int threads);
std::vector<Corners> pack(std::vector<Island> &, const Options &);
Stats measure(const Topology &, Atlas &, int resolution, double gap, Id limit);
double distortion(const Mesh &, Id, const Corners &);
bool intersecting(const std::vector<Corners> &, std::vector<Edge> &, Id limit, double guard = 0);
} // namespace remi_uv
