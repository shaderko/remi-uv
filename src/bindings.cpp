#include "internal.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace remi_uv;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
using Indices = Array<Id>;
using Values = Array<double>;

static void check(const py::array &a, std::initializer_list<int> dims, const char *name) {
    if (a.ndim() != py::ssize_t(dims.size()) || a.shape(0) > INT32_MAX / 4)
        throw std::invalid_argument(name);
    int i = 0;
    for (int d : dims) {
        if (d >= 0 && a.shape(i) != d)
            throw std::invalid_argument(name);
        ++i;
    }
}
static Mesh mesh(const Values &p, const Indices &t, py::object faces, py::object materials, py::object cuts) {
    check(p, {-1, 3}, "positions must be V x 3");
    check(t, {-1, 3}, "triangles must be T x 3");
    Mesh m;
    for (py::ssize_t i = 0; i < p.shape(0); ++i)
        m.positions.push_back({p.at(i, 0), p.at(i, 1), p.at(i, 2)});
    for (py::ssize_t i = 0; i < t.shape(0); ++i)
        m.triangles.push_back({t.at(i, 0), t.at(i, 1), t.at(i, 2)});
    auto field = [&](py::object o, std::vector<Id> &dest) {
        if (o.is_none())
            return;
        auto a = py::cast<Indices>(o);
        check(a, {int(t.shape(0))}, "Expected one ID per triangle");
        dest.assign(a.data(), a.data() + a.size());
    };
    field(faces, m.polygons);
    field(materials, m.materials);
    if (!cuts.is_none()) {
        auto a = py::cast<Indices>(cuts);
        check(a, {-1, 2}, "cuts must be K x 2");
        for (py::ssize_t i = 0; i < a.shape(0); ++i)
            m.cuts.push_back({a.at(i, 0), a.at(i, 1)});
    }
    return m;
}

static py::array_t<Id> pairs(const std::vector<Edge> &v) {
    py::array_t<Id> out({py::ssize_t(v.size()), py::ssize_t(2)});
    for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 2; ++k)
            out.mutable_data()[i * 2 + k] = v[i][k];
    return out;
}
static py::array_t<float> coords(const std::vector<Corners> &v) {
    py::array_t<float> out({py::ssize_t(v.size()), py::ssize_t(3), py::ssize_t(2)});
    auto a = out.mutable_unchecked<3>();
    for (size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            a(i, k, 0) = float(v[i][k].x);
            a(i, k, 1) = float(v[i][k].y);
        }
    return out;
}

static py::dict describe(const Atlas &out, bool with_uvs) {
    const auto &s = out.stats;
    py::dict report;
    report["valid"] = s.valid;
    report["triangle_count"] = s.triangles;
    report["chart_count"] = s.charts;
    report["collapsed_triangles"] = s.collapsed;
    report["degenerate_3d_triangles"] = s.degenerate;
    report["flipped_triangles"] = s.flipped;
    report["flipped_faces"] = s.flipped_faces;
    report["overlap_pairs"] = s.overlaps.size();
    report["overlap_pairs_complete"] = s.complete;
    report["overlaps_checked"] = s.checked;
    report["non_finite_uvs"] = s.nonfinite;
    report["conformal_median"] = s.median;
    report["conformal_p95"] = s.p95;
    report["conformal_max"] = s.worst;
    report["density_p05"] = s.density[0];
    report["density_p50"] = s.density[1];
    report["density_p95"] = s.density[2];
    report["packing_occupancy"] = s.occupancy;
    report["uv_bounds"] = s.bounds;
    report["minimum_gap_px"] = s.minimum_gap < 0 ? py::none() : py::cast(s.minimum_gap);
    report["gap_valid"] = s.gap_valid;
    py::dict result;
    result["stats"] = report;
    result["classification"] = out.classification;
    result["seams"] = pairs(out.seams);
    result["chart_ids"] = py::array_t<Id>(out.chart_ids.size(), out.chart_ids.data());
    result["overlaps"] = pairs(s.overlaps);
    if (!out.part_ids.empty())
        result["part_ids"] = py::array_t<Id>(out.part_ids.size(), out.part_ids.data());
    if (with_uvs)
        result["uvs"] = coords(out.uvs);
    return result;
}
PYBIND11_MODULE(remi_uv, module) {
    using namespace pybind11::literals;
    module.doc() = "Seam-aware native UV atlasing";
    module.attr("__version__") = "0.3.0";
    module.def(
        "unwrap",
        [](const Values &p, const Indices &t, py::object faces, py::object materials, py::object cuts,
           int resolution, double gap, std::string profile, int threads) {
            auto m = mesh(p, t, faces, materials, cuts);
            Atlas out;
            {
                py::gil_scoped_release release;
                out = unwrap(m, {resolution, gap, profile, threads});
            }
            return describe(out, true);
        },
        "positions"_a, "triangles"_a, py::kw_only(), "polygons"_a = py::none(), "materials"_a = py::none(),
        "cuts"_a = py::none(), "resolution"_a = 2048, "gap"_a = 4., "profile"_a = "BALANCED",
        "threads"_a = 0);
    module.def(
        "validate",
        [](const Values &p, const Indices &t, const Values &uv, py::object faces, int resolution, double gap,
           Id limit) {
            auto m = mesh(p, t, faces, py::none(), py::none());
            check(uv, {int(t.shape(0)), 3, 2}, "Expected per-corner triangle UVs (T,3,2)");
            auto data = uv.unchecked<3>();
            std::vector<Corners> corners(t.shape(0));
            for (size_t i = 0; i < corners.size(); ++i)
                for (int k = 0; k < 3; ++k)
                    corners[i][k] = {data(i, k, 0), data(i, k, 1)};
            Atlas out;
            {
                py::gil_scoped_release release;
                out = validate(m, corners, resolution, gap, limit);
            }
            return describe(out, false);
        },
        "positions"_a, "triangles"_a, "uvs"_a, py::kw_only(), "polygons"_a = py::none(),
        "resolution"_a = 2048, "gap"_a = 0., "max_pairs"_a = 4096);
}
