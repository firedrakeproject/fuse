from fuse import *
from firedrake import *
from finat.ufl import CellBackend
from fuse.serialisation import ElementSerialiser
from fuse.actions import HDivAction
from fuse.tensor_products import TensorProductTriple
from fuse.enriched import EnrichedElement
from test_convert_to_fiat import create_cg1
from test_orientations import interpolate_vs_project, get_expression
import pytest
import numpy as np

vert = Point(0)
edge = Point(1, [Point(0), Point(0)], vertex_num=2)
tri = polygon(3)


def test_dg_examples():
    converter = ElementSerialiser()
    encoded = converter.encode(vert)
    decoded = converter.decode(encoded)
    xs = [DOF(DeltaPairing(), PointKernel(()))]
    dg0 = ElementTriple(decoded, (P0, C0), DOFGenerator(xs, S1))

    # [test_serialise 0]
    converter = ElementSerialiser()
    encoded = converter.encode(dg0)
    decoded = converter.decode(encoded)
    # [test_serialise 1]

    for dof in decoded.generate():
        assert dof.eval(lambda: 1) == 1

    xs = [DOF(DeltaPairing(), PointKernel((-1,)))]
    dg1 = ElementTriple(edge, (P1, C0), DOFGenerator(xs, S2))

    converter = ElementSerialiser()
    encoded = converter.encode(dg1)
    decoded = converter.decode(encoded)

    for dof in decoded.generate():
        assert np.allclose(abs(dof.eval(lambda x: x)), 1)


def test_repeated_objs():
    repeated_edge = Point(1, [vert, vert], vertex_num=2)
    converter = ElementSerialiser()
    encoded = converter.encode(repeated_edge)
    decoded = converter.decode(encoded)
    print(decoded)


def test_cg_examples():
    cells = [vert, edge, tri]

    for cell in cells:
        triple = create_cg1(cell)

        dofs = [d.eval(FuseFunction(lambda *x: x)) for d in triple.generate()]
        converter = ElementSerialiser()
        encoded = converter.encode(triple)
        decoded = converter.decode(encoded)
        for d in decoded.generate():
            dof_val = d.eval(FuseFunction(lambda *x: x))
            assert any([np.allclose(dof_val, dof_val2) for dof_val2 in dofs])


def test_tetrahedron_example():
    triple = periodic_table(0, 3, 3, 2)

    dofs = [d.eval(FuseFunction(lambda *x: x)) for d in triple.generate()]
    converter = ElementSerialiser()
    encoded = converter.encode(triple)
    decoded = converter.decode(encoded)
    for d in decoded.generate():
        dof_val = d.eval(FuseFunction(lambda *x: x))
        assert any([np.allclose(dof_val, dof_val2) for dof_val2 in dofs])


def round_trip(obj):
    converter = ElementSerialiser()
    return converter.decode(converter.encode(obj))


round_trip_params = ([(col, dim, 3, 0) for dim in (2, 3) for col in (0, 1)]
                     + [(col, 2, k, deg) for deg in range(1, 7) for k in range(4) for col in (0, 1)]
                     + [(col, 3, k, deg) for deg in range(1, 3) for k in range(4) for col in (0, 1)]
                     # the serendipity column on the quadrilateral
                     + [(3, 2, k, deg) for deg in range(1, 5) for k in range(4)])


@pytest.mark.parametrize("col,dim,k,deg", round_trip_params)
def test_round_trip_keeps_element(col, dim, k, deg):
    "The decoded element has the same DOFs and orientation matrices as the original."
    elem = periodic_table(col, dim, k, deg)
    decoded = round_trip(elem)
    assert repr(decoded) == repr(elem)
    space = elem.spaces[0]
    assert np.allclose(space.functional_matrix(elem.cell, elem.generate()),
                       space.functional_matrix(elem.cell, decoded.generate()))
    elem.to_fiat()
    decoded.to_fiat()
    for d in elem.matrices:
        for e in elem.matrices[d]:
            for v in elem.matrices[d][e]:
                assert np.allclose(elem.matrices[d][e][v], decoded.matrices[d][e][v]), (d, e, v)


def leaf_factors(elem):
    "The element triples a tensor product or enriched element is built from."
    if isinstance(elem, EnrichedElement):
        return [f for sub in elem.sub_elements for f in leaf_factors(sub)]
    if isinstance(elem, TensorProductTriple):
        return [f for factor in elem.factors for f in leaf_factors(factor)]
    return [elem]


tensor_round_trip_params = ([(2, k, deg) for deg in range(1, 4) for k in range(4)]
                            + [(3, k, deg) for deg in range(1, 3) for k in range(4)])


@pytest.mark.parametrize("dim,k,deg", tensor_round_trip_params)
def test_round_trip_keeps_tensor_product_element(dim, k, deg):
    """The decoded Q^- element (column 2) has the same structure, DOFs and
    orientation matrices as the original. These elements have no standalone
    FIAT element, so their DOFs are compared by entity rather than by
    functional."""
    elem = periodic_table(2, dim, k, deg)
    decoded = round_trip(elem)
    assert type(decoded) is type(elem)
    assert repr(decoded) == repr(elem)
    assert decoded.flat == elem.flat and decoded.symmetric == elem.symmetric
    # a factor shared between axes stays a single object: axis permutations
    # are resolved by matching DOFs, which compare by identity
    original, new = leaf_factors(elem), leaf_factors(decoded)
    assert [original.index(f) for f in original] == [new.index(f) for f in new]

    assert len(decoded.generate()) == len(elem.generate())
    assert dict(decoded.entity_ids) == dict(elem.entity_ids)
    assert decoded.matrices.keys() == elem.matrices.keys()
    for d in elem.matrices:
        assert decoded.matrices[d].keys() == elem.matrices[d].keys()
        for e in elem.matrices[d]:
            assert decoded.matrices[d][e].keys() == elem.matrices[d][e].keys()
            for v in elem.matrices[d][e]:
                assert np.allclose(elem.matrices[d][e][v], decoded.matrices[d][e][v]), (d, e, v)


def test_reflected_dofs_round_trip():
    "A generator DOF given as the image of another under a symmetry keeps that symmetry."
    v = [np.array(tri.get_node(tri.ordered_vertices()[i], return_coords=True)) for i in range(3)]
    x = DOF(L2Pairing(), VectorKernel(tuple((v[2] - v[0]) / 2), action=HDivAction))
    s = tri.group.get_member([1, 0, 2])
    elem = ElementTriple(tri, (PolynomialSpace(0, shape=2), C0), DOFGenerator([x, x(s)], S1))
    decoded = round_trip(elem)
    assert decoded.DOFGenerator[0].x[1].kernel.orientation.perm == s.perm
    space = elem.spaces[0]
    assert np.allclose(space.functional_matrix(elem.cell, elem.generate()),
                       space.functional_matrix(elem.cell, decoded.generate()))


def test_cell_group_round_trips():
    "A cell built with a smaller symmetry group than its shape allows keeps that group."
    from sympy.combinatorics import PermutationGroup, Permutation
    vs = [Point(0) for _ in range(3)]
    edges = [Point(1, [vs[1], vs[2]], vertex_num=2), Point(1, [vs[0], vs[2]], vertex_num=2),
             Point(1, [vs[0], vs[1]], vertex_num=2)]
    reflection = GroupRepresentation(PermutationGroup([Permutation([0, 2, 1])]), name="R")
    cell = Point(2, edges, vertex_num=3, edge_orientations={1: [1, 0]}, group=reflection)
    decoded = round_trip(cell)
    assert repr(decoded.group) == repr(cell.group)
    assert [m.perm for m in decoded.group.members()] == [m.perm for m in cell.group.members()]


def test_immersion_node_round_trips():
    "DOFs immersed on an entity other than the first keep that entity."
    side = tri.edges(get_class=True)[0]
    triple = ElementTriple(side, (P0, C0), DOFGenerator([DOF(DeltaPairing(), PointKernel((0,)))], S1))
    assert round_trip(immerse(tri, triple, node=1)).start_node == 1


cg_params = [(0, 0, deg, deg + 0.75) for deg in list(range(1, 3))] + [(1, 0, deg, deg + 0.75) for deg in list(range(1, 3))]
nd_params = [(0, 1, deg, deg - 0.2) for deg in list(range(1, 3))]
rt_params = [(0, 2, deg, deg - 0.2) for deg in list(range(1, 3))]
dg_params = [(0, 3, deg, deg + 0.75) for deg in list(range(0, 3))] + [(1, 3, deg, deg + 0.75) for deg in list(range(0, 3))]
nd2_params = [(1, 1, deg, deg + 0.75) for deg in list(range(1, 3))]
bdm_params = [(1, 2, deg, deg + 0.75) for deg in list(range(1, 3))]


@pytest.mark.parametrize("col,k,deg,conv_rate", cg_params + nd_params + rt_params + dg_params + nd2_params + bdm_params)
def test_post_serialisation_convergence(col, k, deg, conv_rate):
    "Tests that appropriate convergence is still achieved after serialisation."
    check_post_serialisation_convergence(col, k, deg, conv_rate)


# the quadrilateral columns: Q^- (2) and serendipity (3)
quad_conv_params = ([(2, 0, 2, 2.75), (2, 1, 2, 1.8), (2, 2, 2, 1.8), (2, 3, 1, 1.75)]
                    + [(3, 0, 2, 2.75), (3, 1, 2, 2.75), (3, 2, 2, 2.75), (3, 3, 1, 1.75)])


@pytest.mark.parametrize("col,k,deg,conv_rate", quad_conv_params)
def test_post_serialisation_convergence_quad(col, k, deg, conv_rate):
    "Tests that appropriate convergence is still achieved after serialisation on quadrilaterals."
    check_post_serialisation_convergence(col, k, deg, conv_rate, quadrilateral=True)


def check_post_serialisation_convergence(col, k, deg, conv_rate, quadrilateral=False):
    elem = periodic_table(col, 2, k, deg)
    converter = ElementSerialiser()
    encoded = converter.encode(elem)
    elem_decoded = converter.decode(encoded)
    scale_range = range(3, 6)
    diff_inte = [0 for i in scale_range]
    for n in scale_range:
        mesh = UnitSquareMesh(2**n, 2**n, quadrilateral=quadrilateral, cell_backend=CellBackend.FUSE)

        V = FunctionSpace(mesh, elem_decoded.to_ufl())
        x, y = SpatialCoordinate(mesh)
        expr = cos(x*pi*2)*sin(y*pi*2)
        shape = elem.get_value_shape()
        if len(shape) > 0:
            expr = as_vector([expr] * shape[0])
        _, exact = get_expression(V)
        _, diff_inte[n-min(scale_range)] = interpolate_vs_project(V, expr, exact)

    print("interpolation l2 error norms:", diff_inte)
    diff_inte = np.array(diff_inte)
    conv = np.log2(diff_inte[:-1] / diff_inte[1:])
    print("convergence order:", conv)
    assert all([c > conv_rate for c in conv])
