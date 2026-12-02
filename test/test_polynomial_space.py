from fuse import *
import sympy as sp
from fuse.spaces.polynomial_spaces import PolynomialSpace, ConstructedPolynomialSpace
from FIAT.polynomial_set import ONPolynomialSet
from FIAT import polynomial_set
from FIAT.quadrature_schemes import create_quadrature
import numpy as np
import pytest


def test_instantiation():
    cell = polygon(3)

    on_set = P2.to_ON_polynomial_set(cell)
    assert isinstance(on_set, ONPolynomialSet)


def test_unscaled_construction():
    cell = polygon(3)
    composite = P0 + P1
    assert not composite.shape
    on_set = composite.to_ON_polynomial_set(cell)
    assert isinstance(on_set, polynomial_set.PolynomialSet)

    vec_P0 = PolynomialSpace(0, shape=2)
    vec_P1 = PolynomialSpace(1, shape=2)

    composite = vec_P0 + vec_P1
    assert composite.shape
    on_set = composite.to_ON_polynomial_set(cell)
    assert isinstance(on_set, polynomial_set.PolynomialSet)


def test_to_vector():
    cell = polygon(3)

    scalar_set = P2.to_ON_polynomial_set(cell)
    vec_P2 = P2.to_vector(2)
    assert vec_P2.shape
    assert not P2.shape

    vec_set = vec_P2.to_ON_polynomial_set(cell)
    assert vec_set.get_shape() == (2,)
    assert vec_set.get_num_members() == 2 * scalar_set.get_num_members()


def test_restriction():
    cell = polygon(3)
    restricted = P3.restrict(2, 3)

    # doesn't contain constants
    assert restricted.mindegree == 2
    assert restricted.maxdegree == 3

    res_on_set = restricted.to_ON_polynomial_set(cell)
    P3_on_set = P3.to_ON_polynomial_set(cell)
    assert res_on_set.get_num_members() < P3_on_set.get_num_members()

    not_restricted = P3.restrict(0, 3)
    assert isinstance(not_restricted, PolynomialSpace)
    assert not_restricted.mindegree == 0


@pytest.mark.parametrize("shape", [2, 3, (2, 2)])
def test_vector_restriction(shape):
    """Each component of a restricted vector space is the restricted scalar space."""
    cell = polygon(3)
    vec_set = PolynomialSpace(2, shape=shape).restrict(0, 2).to_ON_polynomial_set(cell)
    scalar_set = PolynomialSpace(2).restrict(0, 2).to_ON_polynomial_set(cell)
    num_components = int(np.prod(vec_set.get_shape()))
    assert vec_set.get_num_members() == num_components * scalar_set.get_num_members()

    coeffs = vec_set.get_coeffs().reshape((vec_set.get_num_members(), num_components, -1))
    for c in range(num_components):
        block = coeffs[:, c, :]
        block = block[np.abs(block).sum(axis=1) > 1e-12]
        assert np.allclose(block, scalar_set.get_coeffs())


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_complete_space(deg):
    cell = polygon(3)
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()

    Pd = PolynomialSpace(deg)
    my_space = Pd.to_ON_polynomial_set(cell)

    from FIAT.lagrange import Lagrange
    lg_space = Lagrange(ref_el, deg).poly_set

    Q = create_quadrature(ref_el, 2*(deg+1))
    Qpts, _ = Q.get_points(), Q.get_weights()
    fiat_vals = lg_space.tabulate(Qpts)[(0,) * sd]
    my_vals = my_space.tabulate(Qpts)[(0,) * sd]
    fiat_vals = flatten(fiat_vals)
    my_vals = flatten(my_vals)

    (x, res, _, _) = np.linalg.lstsq(fiat_vals.T, my_vals.T)
    x1 = np.linalg.inv(x)

    assert np.allclose(np.linalg.norm(my_vals.T - fiat_vals.T @ x), 0)
    assert np.allclose(np.linalg.norm(fiat_vals.T - my_vals.T @ x1), 0)
    assert np.allclose(res, 0)


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_rt_construction(deg):
    cell = polygon(3)
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()
    x = sp.Symbol("x")
    y = sp.Symbol("y")
    M = sp.Matrix([[x, y]])

    vec_Pd = PolynomialSpace(deg - 1, shape=2)
    Pd = PolynomialSpace(deg - 1)
    composite = vec_Pd + (Pd.restrict(deg - 2, deg - 1))*M

    assert composite.shape
    assert isinstance(composite, ConstructedPolynomialSpace)
    on_set = composite.to_ON_polynomial_set(cell)

    from FIAT.raviart_thomas import RTSpace
    rt_space = RTSpace(ref_el, deg)

    Q = create_quadrature(ref_el, 2*(deg+1))
    Qpts, _ = Q.get_points(), Q.get_weights()
    fiat_vals = rt_space.tabulate(Qpts)[(0,) * sd]
    my_vals = on_set.tabulate(Qpts)[(0,) * sd]
    fiat_vals = flatten(fiat_vals)
    my_vals = flatten(my_vals)

    (x, res, _, _) = np.linalg.lstsq(fiat_vals.T, my_vals.T)
    x1 = np.linalg.inv(x)
    assert np.allclose(np.linalg.norm(my_vals.T - fiat_vals.T @ x), 0)
    assert np.allclose(np.linalg.norm(fiat_vals.T - my_vals.T @ x1), 0)
    assert np.allclose(res, 0)


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_nedelec_construction(deg):
    cell = polygon(3)
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()

    x = sp.Symbol("x")
    y = sp.Symbol("y")
    M = sp.Matrix([[y, -x]])

    vec_Pk = PolynomialSpace(deg - 1, shape=2)
    Pk = PolynomialSpace(deg - 1)
    nd = vec_Pk + (Pk.restrict(deg - 2, deg - 1))*M
    assert nd.shape
    assert isinstance(nd, ConstructedPolynomialSpace)

    from FIAT.nedelec import NedelecSpace2D
    fiat_nd_space = NedelecSpace2D(ref_el, deg)
    my_nd_space = nd.to_ON_polynomial_set(cell)

    Q = create_quadrature(ref_el, 2*deg + 2)
    Qpts, _ = Q.get_points(), Q.get_weights()
    fiat_vals = fiat_nd_space.tabulate(Qpts)[(0,) * sd]
    my_vals = my_nd_space.tabulate(Qpts)[(0,) * sd]
    fiat_vals = flatten(fiat_vals)
    my_vals = flatten(my_vals)

    # confirm the two tabulations have the same span
    (x, res, _, _) = np.linalg.lstsq(fiat_vals.T, my_vals.T)
    x1 = np.linalg.inv(x)
    assert np.allclose(np.linalg.norm(my_vals.T - fiat_vals.T @ x), 0)
    assert np.allclose(np.linalg.norm(fiat_vals.T - my_vals.T @ x1), 0)
    assert np.allclose(res, 0)


def flatten(coeffs):
    func_shape = coeffs.shape[1:]
    new_shape0 = coeffs.shape[0]
    new_shape1 = np.prod(func_shape)
    newshape = (new_shape0, new_shape1)
    nc = np.reshape(coeffs, newshape)
    return nc


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_3d_nd_construction(deg):
    cell = make_tetrahedron()
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()
    x = sp.Symbol("x")
    y = sp.Symbol("y")
    z = sp.Symbol("z")
    M1 = sp.Matrix([[0, z, -y]])
    M2 = sp.Matrix([[z, 0, -x]])
    M3 = sp.Matrix([[y, -x, 0]])

    vec_Pd = PolynomialSpace(deg - 1, shape=3)
    Pd = PolynomialSpace(deg - 1)
    composite = vec_Pd + (Pd.restrict(deg - 2, deg - 1))*M1 + (Pd.restrict(deg - 2, deg - 1))*M2 + (Pd.restrict(deg - 2, deg - 1))*M3

    assert composite.shape
    assert isinstance(composite, ConstructedPolynomialSpace)
    on_set = composite.to_ON_polynomial_set(ref_el)

    from FIAT.nedelec import NedelecSpace3D
    fiat_nd_space = NedelecSpace3D(ref_el, deg)

    Q = create_quadrature(ref_el, 2*(deg + 1))
    Qpts, _ = Q.get_points(), Q.get_weights()
    fiat_vals = fiat_nd_space.tabulate(Qpts)[(0,) * sd]
    my_vals = on_set.tabulate(Qpts)[(0,) * sd]
    fiat_vals = flatten(fiat_vals)
    my_vals = flatten(my_vals)

    (x, res, _, _) = np.linalg.lstsq(fiat_vals.T, my_vals.T)
    x1 = np.linalg.inv(x)
    assert np.allclose(np.linalg.norm(my_vals.T - fiat_vals.T @ x), 0)
    assert np.allclose(np.linalg.norm(fiat_vals.T - my_vals.T @ x1), 0)
    assert np.allclose(res, 0)


@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_3d_rt_construction(deg):
    cell = make_tetrahedron()
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()
    x = sp.Symbol("x")
    y = sp.Symbol("y")
    z = sp.Symbol("z")
    M = sp.Matrix([[x, y, z]])

    vec_Pd = PolynomialSpace(deg - 1, shape=3)
    Pd = PolynomialSpace(deg - 1)
    composite = vec_Pd + (Pd.restrict(deg - 2, deg - 1))*M

    assert composite.shape
    assert isinstance(composite, ConstructedPolynomialSpace)
    on_set = composite.to_ON_polynomial_set(ref_el)

    from FIAT.raviart_thomas import RTSpace
    rt_space = RTSpace(ref_el, deg)

    Q = create_quadrature(ref_el, 2*(deg + 1))
    Qpts, _ = Q.get_points(), Q.get_weights()
    fiat_vals = rt_space.tabulate(Qpts)[(0,) * sd]
    my_vals = on_set.tabulate(Qpts)[(0,) * sd]
    fiat_vals = flatten(fiat_vals)
    my_vals = flatten(my_vals)

    (x, res, _, _) = np.linalg.lstsq(fiat_vals.T, my_vals.T)
    x1 = np.linalg.inv(x)
    assert np.allclose(np.linalg.norm(my_vals.T - fiat_vals.T @ x), 0)
    assert np.allclose(np.linalg.norm(fiat_vals.T - my_vals.T @ x1), 0)
    assert np.allclose(res, 0)


def serendipity_exponents(deg):
    """Monomial exponents for the scalar 2D serendipity space."""
    return [
        (i, j)
        for i in range(deg + 2)
        for j in range(deg + 2)
        if (i if i >= 2 else 0)
         + (j if j >= 2 else 0) <= deg
    ]


def monomial_tabulation(deg, points):
    """Evaluate the expected serendipity monomials."""
    x, y = points.T

    return np.array([
        x**i * y**j
        for i, j in serendipity_exponents(deg)
    ])


def same_span(A, B, rtol=1e-9):
    """Check equality of row spaces using SVD."""
    def row_basis(M):
        _, s, vh = np.linalg.svd(M, full_matrices=False)

        if len(s) == 0 or s[0] == 0:
            return vh[:0]

        rank = np.sum(s > rtol * s[0])
        return vh[:rank]

    QA = row_basis(A)
    QB = row_basis(B)

    if QA.shape != QB.shape:
        return False

    # Orthogonal projector comparison
    return np.allclose(
        QA.T @ QA,
        QB.T @ QB,
        rtol=rtol,
        atol=rtol,
    )

@pytest.mark.parametrize("deg", [1, 2, 3, 4])
def test_serendipity_space(deg):
    cell = polygon(4)
    ref_el = cell.to_fiat()
    sd = ref_el.get_spatial_dimension()
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    S = PolynomialSpace(deg) + PolynomialSpace(0)*(x**deg*y) + PolynomialSpace(0)*(x*y**deg)
    on_space = S.to_ON_polynomial_set(cell)

    # Use more evaluation points than basis functions.
    rng = np.random.default_rng(12345)
    points = rng.uniform(0.1, 0.9, (200, 2))

    # Tabulate FUSE's converted space.
    F = on_space.tabulate(points)[(0, 0)]

    # Independently tabulate the expected space.
    S = monomial_tabulation(deg, points)

    expected_dim = len(serendipity_exponents(deg))

    assert on_space.get_num_members() == expected_dim
    assert np.linalg.matrix_rank(F) == expected_dim
    assert np.linalg.matrix_rank(S) == expected_dim
    assert same_span(F, S)

