#pragma once

#include <nanobind/nanobind.h>

namespace mada_bindings {

/// The shell surface z = f(x, y) and the CGAL plan mesher.
void bind_shell(nanobind::module_& m);

/// The course fields on triangle meshes: Signed Heat, exact geodesics, contours, stripes and BFF.
void bind_fields(nanobind::module_& m);

/// The tiles, the layer surfaces they lie on, the course tilers and the exact 3D GJK measures.
void bind_tiles(nanobind::module_& m);

/// The NURBS surfaces and their Catalan tilers.
void bind_nurbs(nanobind::module_& m);

/// The quad-brick layer: flat tiles laid on a quad mesh paired into bricks.
void bind_quad_bricks(nanobind::module_& m);

}  // namespace mada_bindings
