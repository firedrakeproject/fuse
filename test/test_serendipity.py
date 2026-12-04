"""The serendipity column of the periodic table, S_r Lambda^k on the
quadrilateral, spans the same spaces as FIAT's elements, with the same number of
DOFs on each entity.

FIAT's BDMCE/BDMCF build their basis for the UFC square [0, 1]^2 whatever the
cell, so the references are built there and tabulated at the mapped points:
the axis aligned affine map between the squares preserves each space.

No Firedrake import: this module is a smoke module.
"""
import numpy as np
import pytest
import FIAT
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import UFCQuadrilateral

from fuse.element_construction import periodic_table

references = {0: FIAT.Serendipity, 1: FIAT.BrezziDouglasMariniCubeEdge,
              2: FIAT.BrezziDouglasMariniCubeFace, 3: FIAT.DPC}


def row_space(M, tol=1e-10):
    _, s, vh = np.linalg.svd(M, full_matrices=False)
    return vh[:int((s > tol * s[0]).sum())]


@pytest.mark.parametrize("k", references.keys())
@pytest.mark.parametrize("deg", [1, 2, 3, 4, 5])
def test_serendipity_column(k, deg):
    # Fourth column of Periodic table
    fe = periodic_table(3, 2, k, deg).to_fiat()
    ref = references[k](UFCQuadrilateral(), deg)

    assert fe.space_dimension() == ref.space_dimension()
    for d, by_entity in fe.entity_dofs().items():
        for e, ids in by_entity.items():
            assert len(ids) == len(ref.entity_dofs()[d][e]), (d, e)

    pts = create_quadrature(fe.ref_el, 2 * deg + 2).get_points()
    tab = lambda el, pts: el.tabulate(0, pts)[(0, 0)].reshape(el.space_dimension(), -1)
    # fuse's square is [-1, 1]^2
    verts = np.array(fe.ref_el.get_vertices())
    assert np.allclose(verts.min(axis=0), -1) and np.allclose(verts.max(axis=0), 1)
    A, B = row_space(tab(fe, pts)), row_space(tab(ref, (pts + 1) / 2))
    assert A.shape == B.shape == (fe.space_dimension(), A.shape[1])
    assert np.allclose(A.T @ A, B.T @ B)
