# remi-uv

A standalone C++17 library for building and validating a single UV atlas.
It accepts indexed triangles, optional polygon and material IDs, and explicit
seam edges. It returns UVs in input triangle-corner order without changing
the geometry. The optional Python extension uses NumPy and releases the GIL
during native work. No Blender installation or GPU is required.

## Python

Use a virtual environment with Python 3.10+ and a C++17 compiler.

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

```python
import numpy as np
import remi_uv

points = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0]], np.float32)
triangles = np.array([[0,1,2], [0,2,3]], np.uint32)
atlas = remi_uv.unwrap(points, triangles, resolution=2048, gap=4,
                       profile="NORMAL_BAKE", polygons=np.array([0, 0]))
print(atlas["stats"])
checked = remi_uv.validate(points, triangles, atlas["uvs"], resolution=2048, gap=4)
assert checked["stats"]["valid"]
```

| Argument | Meaning |
| --- | --- |
| positions, triangles | V × 3 coordinates and T × 3 zero-based triangle indices. Use consistent winding. |
| polygons | Optional T polygon IDs. Internal triangulation diagonals remain uncut. |
| materials | Optional T material IDs. Different materials cannot share a chart. |
| cuts | Optional K × 2 vertex index pairs for hard seams. |
| resolution, gap | Square texture size in pixels and minimum edge-to-edge distance between islands. |
| profile | BALANCED, NORMAL_BAKE, ORGANIC, SCAN, TEXTURE_PAINT, LIGHTMAP or HARD_SURFACE. |
| threads | 0 uses up to eight workers. Use 1 for a single-threaded solve. |

The result includes float32 `uvs` of shape T × 3 × 2, `chart_ids` per triangle,
`seams` as vertex pairs including open boundaries, and a `stats` dictionary.
The validator reports positive-area overlaps, local flips, collapsed faces,
tile bounds, island clearance, density and conformal stretch. A stretch ratio
of 1 preserves angles. Occupancy measures triangle area inside a unit tile.
Overlap reports default to 4,096 pairs and mark truncated results.

## C++

Build the static library with Eigen 3.4 installed. The Python build obtains
Eigen headers through its isolated build dependencies.

```sh
cmake -S . -B build -DREMI_UV_PYTHON=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Link `remi_uv_core` and include [remi_uv.h](include/remi_uv.h). Call
`remi_uv::unwrap(mesh, options)` or `remi_uv::validate(mesh, corners)`.

## How the atlas is built

1. Look for large, thin connected shells using an area-weighted normal
   tensor and thickness. Smooth the facing direction along mesh edges.
   Shorten the dividing seam and favor bends over flat areas. Fit each
   broad side as one conformal map with weak anchors to its projection.
   Send folded or overlapping polygons back to the general solver.
2. For complex, consistently oriented closed meshes of at least 4,000 triangles,
   estimate exposed area from 32 orthographic depth views. Detect recesses by
   smoothing positions on the mesh. Grow exposed patches by weighted geodesic
   distance and refine joins with local graph cuts. Merge weak boundaries.
   For elongated central regions, use the distribution of attached parts
   to choose a cut direction. Split curved parts into panels as needed.
3. Merge remaining face groups in deterministic rounds. Scores account for
   normal change, concavity, shared boundary length and compactness.
   The merge tree provides connected fallback cuts.
4. Project flat regions and solve least-squares conformal maps for curved
   patches in parallel. Split invalid or heavily distorted patches. Retry
   adjacent chart unions, shorten jagged cuts and unfold small remnants.
5. Orient each island using its convex hull. Pack conservative vertical
   silhouettes, reuse interior gaps and search for a common texel scale.
6. Check the actual float32 output using bounding volume hierarchies,
   triangle separation tests and edge-to-edge distances.

The grouping design takes inspiration from [D-Charts](https://www.cs.ubc.ca/labs/imager/tr/2005/Vlad_DCharts/).
The sparse conformal solver follows the energy in
[Least Squares Conformal Maps for Automatic Texture Atlas Generation](https://brunolevy.github.io/papers/LSCM_SIGGRAPH_2002.pdf).
The preference for deep recesses and graph-cut refinement is inspired by
[Katz and Tal's mesh decomposition work](https://gfx.cs.princeton.edu/pubs/Katz_2003_HMD/index.php).
The visibility, grouping and packing heuristics here are specific to remi-uv.

A successful whole-sheet fit reports `classification="SHEET"`. A successful
part-based fit reports `classification="PARTS"` and includes `part_ids`, one
integer per input triangle. Positive IDs identify connected geometric regions
before UV subdivision. Zero marks unclassified faces, often in cavities.
These IDs are useful for inspecting the inferred regions. Use `chart_ids`
and `seams` for the actual UV layout. Region IDs have no semantic meaning
and can vary with orientation and tessellation.

Strict crease profiles (`HARD_SURFACE`, `LIGHTMAP`), explicit cuts and
irregular topology use the general solver. The library retries with
regular grouping if coverage is insufficient, the packed atlas fails
validation or the 95th percentile stretch exceeds 1.20. Coverage requires
at least half the triangles on sheets or one fifth on complex parts.
Preserving large faces can increase local stretch. `validate` reports mesh
characteristics without reconstructing the solver path.

## Limits

Degenerate input faces, impossible seam constraints and gaps too large for
one tile can fail. The solver reports an error instead of returning a partial
atlas. Dense folds and many disconnected fragments can produce small islands.
The gap is measured between separate islands. It does not impose clearance
between two sides of a slit in the same island. No semantic part labels,
mesh simplification, UDIMs or overlapping mirrored stacks are assumed.

The test suite includes a synthetic curved mesh with 103,684 vertices and
206,082 triangles. It reports wall time and revalidates the generated atlas.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). The geometry queries are adapted
from the Remi Blender add-on. The build uses Eigen with EIGEN_MPL2_ONLY
and [pybind11](https://github.com/pybind/pybind11). Their license texts
are in [licenses](licenses).
