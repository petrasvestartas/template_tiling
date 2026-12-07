#include "bindings.hpp"

NB_MODULE(_mada_cpp, m) {
    m.doc() = "The MADA tiling engine in C++: the shell surface, course fields on meshes, flat tiles laid in courses or "
              "on quad bricks, and exact 3D GJK measures. Every heavy loop runs here with the GIL released; Python "
              "receives only the final result. Lengths are in metres, arrays are numpy float64 (int32 for indices).";

    // shell: the surface z = f(x, y) and its plan mesher
    mada_bindings::bind_shell(m);

    // fields: Signed Heat course fields, geodesics, contours, stripes, BFF
    mada_bindings::bind_fields(m);

    // tiles: tiles, layer surfaces, course tilers, GJK measures
    mada_bindings::bind_tiles(m);

    // nurbs: NURBS surfaces and their tilers
    mada_bindings::bind_nurbs(m);

    // quad bricks: the top layer laid on a quad mesh paired into bricks
    mada_bindings::bind_quad_bricks(m);
}
