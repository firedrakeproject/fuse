"""The PEERS element (Arnold, Brezzi & Douglas 1984), built by composition.

    PEERS = (RT + B)^2 x DG0^2 x CG1

Every operation is a FUSE one: RT + B is an enrichment, (RT + B)^2 a
``VectorTriple`` stacking two contravariant Piola mapped rows, DG0^2 a
``VectorTriple`` of a scalar element, and the product a ``MixedTriple``.
"""
import pytest
import numpy as np
import sympy as sp
from firedrake import *
from finat.ufl import CellBackend
# fuse after firedrake, so that fuse's HDiv and L2 are the ones in scope
from fuse import *
from test_2d_examples_docs import construct_rt
from test_convert_to_fiat import create_cg1


def construct_div_free_bubble(tri=None):
    """B = (tri, (span{curl b}, C0), [([<curl b, v>], S1)]), b = l0 l1 l2.

    The kernel carries the (d-1)-form action on vector proxies (HDiv)."""
    if tri is None:
        tri = polygon(3)
    x, y = sp.symbols("x y")
    s3 = sp.sqrt(3)
    # barycentric cubic bubble on the default FUSE triangle, up to scale
    b = (y + s3/3)*(s3*x + y - 2*s3/3)*(-s3*x + y - 2*s3/3)
    curl_b = [sp.expand(sp.diff(b, y)), sp.expand(-sp.diff(b, x))]
    space = PolynomialSpace(0).restrict(-1, 0)*sp.Matrix([curl_b])
    xs = [DOF(L2Pairing(), PolynomialKernel(curl_b, symbols=(x, y), action=HDiv))]
    return ElementTriple(tri, (space, C0), DOFGenerator(xs, S1))


def construct_dg0(tri=None):
    """DG0 = (tri, (P0, L2), [([<1, v>], S1)])."""
    if tri is None:
        tri = polygon(3)
    xs = [DOF(L2Pairing(), PolynomialKernel(1))]
    return ElementTriple(tri, (P0, L2), DOFGenerator(xs, S1))


def construct_peers(tri=None):
    if tri is None:
        tri = polygon(3)
    stress = VectorTriple(construct_rt(tri) + construct_div_free_bubble(tri))
    displacement = VectorTriple(construct_dg0(tri))
    rotation = create_cg1(tri)
    return MixedTriple(stress, displacement, rotation)


def test_enriched_rt():
    tri = polygon(3)
    bubble = construct_div_free_bubble(tri)
    rtb = construct_rt(tri) + bubble
    assert bubble.pullback() == "contravariant Piola"
    assert rtb.pullback() == "contravariant Piola"
    assert rtb.num_dofs() == 4
    # unisolvent: the dual matrix is block triangular, curl b has no normal flux
    assert rtb.to_fiat().space_dimension() == 4


def test_bubble_orientation_is_trivial():
    # M^B_g = 1 for all g in S3, since l0 l1 l2 is invariant
    bubble = construct_div_free_bubble()
    bubble.to_ufl()
    for mat in bubble.matrices[2][0].values():
        assert np.allclose(mat, 1)


def test_peers_structure():
    peers = construct_peers()
    stress, displacement, rotation = peers.sub_elements
    assert stress.get_value_shape() == (2, 2)
    assert stress.pullback() == "contravariant Piola"
    assert displacement.get_value_shape() == (2,)
    # 2 x (3 edge + 1 bubble) + 2 x 1 + 3
    assert peers.num_dofs() == 13
    # M_PEERS restricted to the stress is the RT + B matrix on each row
    base = stress.base
    stress.to_ufl()
    for dim, ents in stress.matrices.items():
        for e, by_g in ents.items():
            for g, mat in by_g.items():
                assert np.allclose(mat, np.kron(base.matrices[dim][e][g], np.eye(2)))
    ue = peers.to_ufl()
    assert [type(s.pullback).__name__ for s in ue.sub_elements] == \
        ["ContravariantPiola", "IdentityPullback", "IdentityPullback"]


@pytest.mark.parametrize("lam", [1.0, 1e3])
def test_peers_elasticity_convergence(lam):
    mu = 1.0

    def compliance(s):
        return (s - lam/(2*mu + 2*lam)*tr(s)*Identity(2))/(2*mu)

    def asym(t):
        return t[0, 1] - t[1, 0]

    element = construct_peers().to_ufl()
    errs = []
    for n in [4, 8, 16]:
        mesh = UnitSquareMesh(n, n, cell_backend=CellBackend.FUSE)
        x = SpatialCoordinate(mesh)
        W = FunctionSpace(mesh, element)

        u_ex = as_vector([sin(pi*x[0])*sin(pi*x[1]), x[0]*x[1]*(1 - x[0])*(1 - x[1])])
        eps = sym(grad(u_ex))
        sig_ex = 2*mu*eps + lam*tr(eps)*Identity(2)
        r_ex = 0.5*asym(grad(u_ex))
        f = -div(sig_ex)

        sigma, u, r = TrialFunctions(W)
        tau, v, s = TestFunctions(W)
        a = (inner(compliance(sigma), tau) + inner(div(tau), u) + inner(asym(tau), r)
             + inner(div(sigma), v) + inner(asym(sigma), s))*dx
        L = -inner(f, v)*dx
        w = Function(W)
        solve(a == L, w, solver_parameters={"ksp_type": "preonly", "pc_type": "lu",
                                            "pc_factor_mat_solver_type": "mumps"})
        sh, uh, rh = w.subfunctions
        errs.append([errornorm(sig_ex, sh), errornorm(u_ex, uh), errornorm(r_ex, rh),
                     sqrt(assemble(inner(div(sh) + f, div(sh) + f)*dx))])
    errs = np.array(errs)
    rates = np.log2(errs[:-1]/errs[1:])
    print(errs, rates)
    # PEERS is first order in every variable
    assert (rates[-1] > 0.9).all()
