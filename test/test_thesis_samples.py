"""The FUSE code samples printed in the thesis (chapter "FUSE code samples").

The body of each ``sample_*`` function is the listing as printed, so that a
change to the API that breaks a printed sample breaks this file. Keep the two
in step: when a sample here changes, change the thesis listing too.

Run as a script to write the tikz diagram of every sample::

    python test/test_thesis_samples.py <output directory>
"""
import sys
import pytest
from fuse import *
import numpy as np
import sympy as sp
from finat.element_factory import create_element


def sample_cg3():
    """The step by step construction of CG3 at the start of the chapter."""
    tri = polygon(3)
    edge = tri.edges()[0]
    vert = tri.vertices()[0]
    V = (P3, C0)

    vert_xs = [DOF(DeltaPairing(), PointKernel(()))]
    verts = ElementTriple(vert, (P0, C0), DOFGenerator(vert_xs, S1))
    edge_xs = [DOF(DeltaPairing(), PointKernel((-1/3,)))]
    edges = ElementTriple(edge, (P1, C0), DOFGenerator(edge_xs, S2))

    v_dofs = DOFGenerator([immerse(tri, verts)], C3)
    e_dofs = DOFGenerator([immerse(tri, edges)], C3)
    i_dofs = DOFGenerator([DOF(DeltaPairing(), PointKernel((0, 0)))], S1)
    cg3 = ElementTriple(tri, V, [v_dofs, e_dofs, i_dofs])
    return cg3


def sample_ned1_tet():
    """codeNed1: lowest order Nedelec on a tetrahedron."""
    deg = 1
    tet = make_tetrahedron()
    edge = tet.edges()[0]

    x = sp.Symbol("x")
    y = sp.Symbol("y")
    z = sp.Symbol("z")

    M1 = sp.Matrix([[0, z, -y]])
    M2 = sp.Matrix([[z, 0, -x]])
    M3 = sp.Matrix([[y, -x, 0]])

    vec_Pd = PolynomialSpace(deg - 1, shape=3)
    Pd = PolynomialSpace(deg - 1)
    nd_space = vec_Pd + (Pd.restrict(deg - 2, deg - 1))*M1 \
                      + (Pd.restrict(deg - 2, deg - 1))*M2 \
                      + (Pd.restrict(deg - 2, deg - 1))*M3

    edge_xs = [DOF(L2Pairing(), VectorKernel(1, action=HCurl))]
    dofs = DOFGenerator(edge_xs, S1)

    edges = ElementTriple(edge, (P0, L2), dofs)
    tet_xs = [immerse(tet, edges)]
    edge_dofs = DOFGenerator(tet_xs, tet_edges)

    ned = ElementTriple(tet, (nd_space, L2), [edge_dofs])
    return ned


def sample_mini():
    """sumCode: CG1 enriched with a cubic bubble (the velocity space of the
    mini element)."""
    cell = polygon(3)
    vert = cell.vertices()[0]
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    r3 = np.sqrt(3)
    f = (3*r3/4)*(y + r3/3)*(r3*x + y - 2*r3/3)*(-r3*x + y - 2*r3/3)
    space = P0*f
    bubble_xs = [DOF(DeltaPairing(), PointKernel((0, 0)))]
    bubble = ElementTriple(cell, (space, C0), DOFGenerator(bubble_xs, S1))

    xs = [DOF(DeltaPairing(), PointKernel(()))]
    vert_dg0 = ElementTriple(vert, (P0, C0), DOFGenerator(xs, S1))
    vert_xs = [immerse(cell, vert_dg0)]

    dofs = [DOFGenerator(vert_xs, C3)]
    cg1 = ElementTriple(cell, (P1, C0), dofs)

    p1b3 = bubble + cg1
    return p1b3


def sample_cg1_cg2():
    """tensorCode: CG1 x CG2 on a quadrilateral.

    A DOF generator belongs to the triple it is given to, so CG1 and CG2 each
    make their own generator for the vertices."""
    edge = line()
    vert = edge.vertices()[0]

    xs = [DOF(DeltaPairing(), PointKernel(()))]
    dg0 = ElementTriple(vert, (P0, C0), DOFGenerator(xs, S1))

    def verts():
        return [DOFGenerator([immerse(edge, dg0)], S2)]
    center = [DOFGenerator([DOF(DeltaPairing(), PointKernel((0,)))], S1)]

    cg1 = ElementTriple(edge, (P1, C0), verts())
    cg2 = ElementTriple(edge, (P2, C0), verts() + center)

    elem = tensor_product(cg1, cg2)
    return elem


def construct_div_free_bubble(tri):
    x, y = sp.symbols("x y")
    s3 = sp.sqrt(3)
    # barycentric cubic bubble on the default FUSE triangle, up to scale
    b = (y + s3/3)*(s3*x + y - 2*s3/3)*(-s3*x + y - 2*s3/3)
    curl_b = [sp.expand(sp.diff(b, y)), sp.expand(-sp.diff(b, x))]
    space = P0.restrict(-1, 0)*sp.Matrix([curl_b])
    xs = [DOF(L2Pairing(),
              PolynomialKernel(curl_b, symbols=(x, y), action=HDiv))]
    return ElementTriple(tri, (space, C0), DOFGenerator(xs, S1))


def construct_peers():
    tri = polygon(3)
    rt = periodic_table(0, 2, 2, 1, cell=tri)
    dg0 = periodic_table(0, 2, 3, 1, cell=tri)
    stress = VectorTriple(rt + construct_div_free_bubble(tri))
    displacement = VectorTriple(dg0)
    rotation = periodic_table(0, 2, 0, 1, cell=tri)
    return MixedTriple(stress, displacement, rotation)


def sample_peers():
    """PEERSCode: the PEERS element."""
    return construct_peers()


def sample_ned1_quad():
    """NedQuadCode: lowest order Nedelec on a quadrilateral, with tensor
    product symmetry and with the full symmetry of the square."""
    edge = line()
    vert = edge.vertices()[0]

    xs = [DOF(DeltaPairing(), PointKernel(()))]
    dg0_vert = ElementTriple(vert, (P0, C0), DOFGenerator(xs, S1))

    verts = [DOFGenerator([immerse(edge, dg0_vert)], S2)]

    cg1 = ElementTriple(edge, (P1, C0), verts)

    dg0_xs = [DOF(L2Pairing(), VectorKernel(1, action=HCurl))]
    dg0 = ElementTriple(edge, (P0, C0), DOFGenerator(dg0_xs, S1))

    tensor_elem = tensor_product(cg1, dg0) + tensor_product(dg0, cg1)
    full_symmetry_elem = tensor_elem.flatten()
    return tensor_elem, full_symmetry_elem


def samples():
    """Every element the samples construct, by name, with its DOF count."""
    ned_tensor, ned_full = sample_ned1_quad()
    return {
        "cg3": (sample_cg3(), 10),
        "ned1_tet": (sample_ned1_tet(), 6),
        "mini": (sample_mini(), 4),
        "cg1_cg2": (sample_cg1_cg2(), 6),
        "peers": (sample_peers(), 13),
        "ned1_quad_tensor": (ned_tensor, 4),
        "ned1_quad_full": (ned_full, 4),
    }


@pytest.fixture(scope="module")
def all_samples():
    return samples()


@pytest.mark.parametrize("name", ["cg3", "ned1_tet", "mini", "cg1_cg2", "peers",
                                  "ned1_quad_tensor", "ned1_quad_full"])
def test_sample(all_samples, name):
    elem, ndofs = all_samples[name]
    assert len(elem.generate()) == ndofs
    # the element converts, which checks the dual basis is unisolvent
    assert create_element(elem.to_ufl()).space_dimension() == ndofs
    tikz = elem.to_tikz()
    assert tikz.startswith("\\begin{tikzpicture}")


@pytest.mark.parametrize("name", ["cg3", "ned1_tet", "mini", "cg1_cg2", "peers",
                                  "ned1_quad_tensor", "ned1_quad_full"])
def test_sample_diagram_shows_every_dof(all_samples, name):
    """Every DOF gets a glyph, and no two glyphs are drawn identically on top
    of each other."""
    elem, ndofs = all_samples[name]
    glyphs = elem._placed_glyphs()
    assert len(glyphs) == ndofs

    def key(g):
        direction = None if g.direction is None else tuple(np.round(g.direction, 8))
        return (tuple(np.round(g.coord, 8)), direction, g.colour, g.moment, g.trace is None)
    assert len({key(g) for g in glyphs}) == ndofs
    tikz = elem.to_tikz()
    moments = sum(g.moment for g in glyphs)
    assert tikz.count("fill=white") == moments


if __name__ == "__main__":
    import os
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    for name, (elem, _) in samples().items():
        with open(os.path.join(out, f"{name}.tex"), "w") as f:
            f.write(elem.to_tikz() + "\n")
        print(f"wrote {name}.tex")
