#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace remi_uv {
using Id = uint32_t;
using Edge = std::array<Id, 2>;
using Triangle = std::array<Id, 3>;

struct Point {
    double x = 0, y = 0;
    Point operator+(Point b) const { return {x + b.x, y + b.y}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y}; }
    Point operator*(double s) const { return {x * s, y * s}; }
};
struct Position {
    double x = 0, y = 0, z = 0;
    Position operator+(Position b) const { return {x + b.x, y + b.y, z + b.z}; }
    Position operator-(Position b) const { return {x - b.x, y - b.y, z - b.z}; }
    Position operator*(double s) const { return {x * s, y * s, z * s}; }
};
using Corners = std::array<Point, 3>;
struct Mesh {
    std::vector<Position> positions;
    std::vector<Triangle> triangles;
    // Optional per-triangle arrays. Triangles from a polygon stay together.
    std::vector<Id> polygons, materials;
    std::vector<Edge> cuts;
};
struct Options {
    int resolution = 2048;
    double gap = 4;
    std::string profile = "BALANCED";
    int threads = 0;
};
struct Stats {
    Id triangles = 0, charts = 0, collapsed = 0, degenerate = 0, flipped = 0, nonfinite = 0;
    bool complete = true, checked = false, gap_valid = false, valid = false;
    double minimum_gap = -1, occupancy = 0, median = 0, p95 = 0, worst = 0;
    std::array<double, 3> density{};
    std::array<double, 4> bounds{};
    std::vector<Id> flipped_faces;
    std::vector<Edge> overlaps;
};
struct Atlas {
    std::vector<Corners> uvs;
    std::vector<Id> chart_ids;
    std::vector<Edge> seams;
    std::string classification;
    Stats stats;
    // Inferred geometric regions before UV subdivision. Empty on other
    // paths. Zero denotes the unclassified part of the surface.
    std::vector<Id> part_ids;
};
Atlas unwrap(const Mesh &mesh, const Options &options = {});
Atlas validate(const Mesh &mesh, const std::vector<Corners> &uvs, int resolution = 2048, double gap = 0,
               Id max_pairs = 4096);
} // namespace remi_uv
