from fuse.triples import ElementTriple
from fuse.cells import TensorProductPoint
import numpy as np
from finat.ufl import TensorProductElement, FuseElement, HDivElement, HCurlElement
from itertools import product, permutations
from functools import reduce
from collections import defaultdict


def tensor_product(*factors, matrices=True):
    if not all(isinstance(f, ElementTriple) for f in factors):
        raise ValueError("All components of Tensor Product need to be a Fuse Triple.")
    return TensorProductTriple(*factors, matrices=matrices)


def symmetric_tensor_product(*factors, matrices=True):
    if not all(isinstance(f, ElementTriple) for f in factors):
        raise ValueError("All components of Tensor Product need to be a Fuse Triple.")
    return TensorProductTriple(*factors, matrices=matrices, symmetric=True)


def flatten_dictionary(tensor_dict):
    counters = {}
    flat_dict = {}
    for dim in tensor_dict.keys():
        total_dim = sum(dim)
        if total_dim not in counters.keys():
            counters[total_dim] = 0
            flat_dict[total_dim] = {}
        for i in range(len(tensor_dict[dim].keys())):
            flat_dict[total_dim][i + counters[total_dim]] = tensor_dict[dim][i]
        counters[total_dim] += len(tensor_dict[dim].keys())
    return flat_dict


def one_dim_signature(elem):
    """What makes two one-dimensional elements interchangeable as axes.

    Axes may be swapped only between factors describing the same space. That
    cannot be decided by identity: an axis is often built by calling the same
    constructor twice, giving equal elements on distinct cells. Compare what
    determines the space instead -- its polynomial and Sobolev spaces, and how
    its DOFs are distributed over entities. The last of these is what
    separates, say, CG2 from DG2, whose spaces print the same but which place
    their DOFs differently.
    """
    entity_assoc = elem._entity_associations(elem.generate(), overall=False)[0]
    return (str(elem.spaces[0]), str(elem.spaces[1]), elem.pullback(),
            tuple(sorted((d, tuple(len(v) for v in ents.values()))
                         for d, ents in entity_assoc.items())))


def one_dim_dof_keys(elem, out=None):
    """Map each of ``elem``'s generated DOFs to a per-axis key.

    A tensor product DOF is a tuple with one component per factor, but a
    factor may itself be a product, so a component can be a nested tuple.
    Descending to the one-dimensional leaves gives every DOF a flat key with
    one entry per spatial axis, which is what an axis permutation acts on.

    Each axis contributes ``(signature, position, entity_dimension)`` rather
    than the DOF itself, so that axes built separately but describing the same
    space match -- while axes describing different spaces still do not,
    leaving such a product correctly asymmetric. The dimension travels along
    so callers can still tell which axes an entity extends along.
    """
    if out is None:
        out = {}
    from fuse.enriched import EnrichedElement
    if isinstance(elem, EnrichedElement):
        # Checked before TensorProductTriple, which it subclasses.
        one_dim_dof_keys(elem.A, out)
        one_dim_dof_keys(elem.B, out)
    elif isinstance(elem, TensorProductTriple):
        sub_keys = [one_dim_dof_keys(f) for f in elem.factors]
        for dof in elem.generate():
            out[dof] = sum((sub_keys[i][comp] for i, comp in enumerate(dof)), ())
    else:
        # for dof in elem.generate():
        #     out[dof] = (dof,)
        signature = one_dim_signature(elem)
        for position, dof in enumerate(elem.generate()):
            out[dof] = ((signature, position, dof.cell_defined_on.dim()),)
    return out


class TensorProductTriple(ElementTriple):

    # Axis permutations the DOF set is not closed under, recorded by
    # _fill_axis_permutations and read by _resolve_symmetry.
    _closure_failures = frozenset()

    def __init__(self, *factors, flat=False, symmetric=None, matrices=True):
        if len(factors) < 2:
            raise ValueError("Cannot create a tensor product with fewer than 2 factors")
        self.factors = factors
        pullback = set(f.pullback() for f in factors) - {"identity"}
        if len(pullback) > 1:
            raise ValueError("Tensor product factors must only contain 1 type of non-identity pullback.")
        self._pullback = pullback.pop() if pullback else "identity"
        larger = lambda a, b: a if a >= b else b
        self.spaces = [reduce(larger, (f.spaces[0] for f in factors)),
                       reduce(larger, (f.spaces[1] for f in factors))]

        self.DOFGenerator = [f.DOFGenerator for f in self.factors]
        self.cell = TensorProductPoint(*[f.cell for f in factors])
        # ``symmetric=None`` means derive it from whether the DOF set is
        # actually closed under axis permutation; True additionally asserts
        # that it is, False opts out of building the axis-swap orientations.
        self.requested_symmetric = symmetric
        self.symmetric = True if symmetric is None else symmetric
        self.flat = flat
        if self.flat:
            self.unflat_cell = self.cell
            self.cell = self.cell.flatten()
        self.dofs = self.generate()

        self.mat_transformer = getattr(self, "mat_transformer", None)
        self.proxy = getattr(self, "proxy", None)
        self.apply_matrices = matrices
        if self.apply_matrices:
            self.setup_matrices()

        self.pure_perm = not matrices

    @property
    def sub_elements(self):
        return self.factors

    def pullback(self):
        return self._pullback

    def sobolev_space(self):
        spaces = {f.sobolev_space() for f in self.factors}
        if len(spaces) != 1:
            raise NotImplementedError(f"Tensor products of factors in different Sobolev spaces ({', '.join(sorted(spaces))}) are not supported yet")
        return spaces.pop()

    @property
    def form_degree(self):
        return min(sum(comp.cell_defined_on.dim() for comp in dof) for dof in self.generate())

    def __repr__(self):
        return f"TensorProd({','.join(['{}' for f in self.factors])})".format(*(repr(f) for f in self.factors))

    def _entity_associations(self, dofs, overall=True):
        return self.entity_assocs, None, None

    def setup_matrices(self):
        if self.flat and not self.symmetric:
            raise NotImplementedError("Matrices for flattened cells that are not symmetric not supported")
        for f in self.factors:
            f.to_ufl()
        dofs = self.generate()
        dof_keys, key_to_index = self._axis_key_maps(dofs)
        # Reset closure_failures as we are constructing matrices
        self._closure_failures = set()

        oriented_mats_by_entity, flat_by_entity = self._initialise_entity_dicts(dofs, tensor=True)
        if self.flat:
            cell = self.unflat_cell
        else:
            cell = self.cell
        top = cell.to_fiat().get_topology()
        for dim in top.keys():
            total_dim = sum(dim) if self.flat else dim
            f_ents = [f.cell.get_topology()[d].keys() for f, d in zip(self.factors, dim)]
            ents = list(product(*(f_ents)))
            comp_os = cell.component_orientations()
            for e, sub_ents in enumerate(ents):
                ent_dofs = self.entity_ids[total_dim][self.ent_mapping[dim][sub_ents]]
                if len(ent_dofs) >= 1:
                    sub_mat = oriented_mats_by_entity[dim][e]
                    mats = [f.generation_order_matrices()[d][ent] for f, d, ent in zip(self.factors, dim, sub_ents)]
                    ent_ids = [f.entity_ids[d][ent] for f, d, ent in zip(self.factors, dim, sub_ents)]
                    os = list(product(*([mat.keys() for mat in mats])))
                    for o in os:
                        sub_mats = [mat[o_f][np.ix_(ent_id, ent_id)] for mat, o_f, ent_id in zip(mats, o, ent_ids)]
                        if self.mat_transformer is not None:
                            o_classes = [f.cell.orientation_key_to_member(o_f) for f, o_f in zip(self.factors, o)]
                            combined_sub_mat = self.mat_transformer(*sub_mats, o_classes)
                        else:
                            combined_sub_mat = reduce(lambda acc, x: np.kron(acc, x), sub_mats)
                        new_o = comp_os[dim][o]
                        if new_o in sub_mat.keys():
                            sub_mat[new_o][np.ix_(ent_dofs, ent_dofs)] = np.matmul(sub_mat[new_o][np.ix_(ent_dofs, ent_dofs)], combined_sub_mat)
                        # sub_mat[new_o][np.ix_(ent_dofs, ent_dofs)] = np.eye(np.matmul(sub_mat[new_o][np.ix_(ent_dofs, ent_dofs)], combined_sub_mat).shape[0])
                    if self.flat:
                        entity = self.cell.d_entities(total_dim)[self.ent_mapping[dim][sub_ents]]
                        self._fill_axis_permutations(entity, dim, ent_dofs, sub_mat, dof_keys, key_to_index)

        if self.flat:
            oriented_mats_by_entity = flatten_dictionary(oriented_mats_by_entity)

        self.matrices = oriented_mats_by_entity
        self.reversed_matrices = self.reverse_dof_perms(self.matrices)

        if self.flat:
            self._snapshot_generation_order()
            self._regroup_matrices()

        self._resolve_symmetry()

    def _resolve_symmetry(self):
        """Reconcile ``self.symmetric`` with observed matrix construction.
        """
        closed = not self._closure_failures
        if self.requested_symmetric is None:
            self.symmetric = closed
        elif self.requested_symmetric and not closed:
            raise NotImplementedError(
                "%r was declared symmetric but its DOFs are not closed under "
                "axis permutation %r" % (self, sorted(self._closure_failures)))

    def _orientation_value_change(self, entity, key):
        """Change of value an orientation induces on this element's DOFs.

        Reorienting an entity moves its basis vectors, and how a DOF responds
        depends on what it measures: an H(div) DOF integrates against a
        normal, an H(curl) DOF against a tangent, a scalar DOF against
        nothing. The proxy says which (see ``_measured_direction``), so ask it
        rather than special-casing the family here.

        There are exactly three ways to have no change of value, and each is a
        positive statement rather than a failure to work one out:

        - the element is scalar valued, so no direction moves;
        - the proxy measures nothing on an entity of this dimension (H(div)
          has no normal on a cell interior);
        - the direction has been carried onto a *different* DOF's rather than
          rescaled, so the transport permutation being built alongside already
          accounts for it. An H(curl) axis swap exchanges the two tangential
          components, and transport finds the exchanged DOF. H(div) is the
          opposite case: every DOF on a facet shares its normal, so the
          permutation has nowhere to put the flip and it surfaces here.
        """
        if self.proxy is None:
            return 1
        member = entity.orientation_key_to_member(key)

        def spanning(ent):
            # The vectors spanning the entity, in the containing cell's frame.
            return np.array(self.cell.basis_vectors(entity=ent), dtype=float)[:ent.dimension]

        # Guard the direction alone: the shapes it declines are the second
        # case above. Failures in basis_vectors are bugs and must propagate.
        try:
            ref = np.asarray(_measured_direction(self.proxy, spanning(entity)), dtype=float).ravel()
            new = np.asarray(_measured_direction(self.proxy, spanning(entity.orient(~member))), dtype=float).ravel()
        except ValueError:
            return 1

        norm = ref.dot(ref)
        if norm == 0:
            raise ValueError("%r measures a degenerate direction on %r" % (self.proxy, entity))
        ratio = new.dot(ref) / norm
        if not np.isclose(abs(ratio), 1.0):
            return 1
        # Only the sign carries information; snap to integer so the matrices stay exact
        # signed permutations under inversion and reindexing.
        return 1 if ratio > 0 else -1

    def _axis_key_maps(self, dofs):
        """Per-axis keys for ``dofs`` on one dimensional entities, indexed both ways.

        Returns ``(dof_keys, key_to_index)`` where ``dof_keys`` maps a
        DOF index to its one_dim key and ``key_to_index`` inverts that.
        """
        leaves = one_dim_dof_keys(self)
        dof_keys = {i: leaves[dof] for i, dof in enumerate(dofs)}
        key_to_index = {key: i for i, key in dof_keys.items()}
        return dof_keys, key_to_index

    def _snapshot_generation_order(self):
        """Keep a copy of the matrices indexed in generation DOF order.
        """
        self._gen_order_matrices = {dim: {e: {o: mat.copy() for o, mat in os.items()}
                                          for e, os in ents.items()}
                                    for dim, ents in self.matrices.items()}

    def _regroup_matrices(self):
        """Re-express the orientation matrices in closure DOF order.

        FUSE generates tensor-product and enriched DOFs in an interleaved
        order.
        Firedrake packs each cell's closure DOFs by entity dimension
        and, within a dimension, by entity number, and applies these matrices
        in that order.
        """
        grouped = [dof
                   for total_dim in sorted(self.entity_ids)
                   for ent in sorted(self.entity_ids[total_dim])
                   for dof in self.entity_ids[total_dim][ent]]
        n = len(grouped)
        # Kept so callers can map a generated DOF to the row it ends up in,
        # rather than reproducing this ordering and drifting out of step.
        self.closure_order = grouped
        if grouped == list(range(n)):
            # already in order
            return
        ix = np.ix_(grouped, grouped)
        for mats in (self.matrices, self.reversed_matrices):
            for ents in mats.values():
                for os in ents.values():
                    for k in list(os.keys()):
                        os[k] = os[k][ix].copy()

    def _fill_axis_permutations(self, entity, dim, ent_dofs, sub_mat, dof_keys, key_to_index):
        """Populate the axis-permuting orientations of an entity.

        Orientations are keyed ``2**d * eo + io``, with ``eo`` the extrinsic
        orientation (which axis permutation) and ``io`` the intrinsic one
        (which axes are reflected) -- see
        ``fuse.utils.canonical_tensor_orientation_key``. The per-entity loop in
        ``setup_matrices`` reaches only the reflections, ``eo == 0``, because it
        enumerates products of the factors' own orientations and those cannot
        permute axes. This fills the rest, as

            ``M[2**d * eo + io] = M[io] @ (value_change * P_axis_perm)``

        ``P_axis_perm`` comes from the per-axis keys: permuting the key of a DOF
        names its image, so looking that key up gives the permutation directly,
        for any number of axes and across enriched summands. ``value_change``
        comes from the element's proxy, and is owed only for the permutation
        itself since ``M[io]`` already carries the reflection's.

        An entity whose DOFs are not closed under some permutation is recorded
        in ``_closure_failures``, leaving those orientations as the identity;
        ``_resolve_symmetry`` reads that to decide whether the element is
        symmetric at all.
        """
        entity_dim = sum(dim) if isinstance(dim, tuple) else dim
        if entity_dim < 2 or not ent_dofs:
            # Points and intervals have no non-trivial axis permutations.
            return

        # These are the DOF keys in the order this entity's block uses.
        keys = [dof_keys[dof] for dof in ent_dofs]

        # Which of a key's axes this entity extends along, read from the DOFs
        # rather than from `dim` so that one code path serves hex cells, hex
        # faces, and factors that are themselves flattened quads. Key entries
        # are (signature, position, dimension); an entity extends along the
        # one dimensional ones.
        spanned_axes_set = {tuple(i for i, axis in enumerate(key) if axis[2] == 1) for key in keys}
        if len(spanned_axes_set) != 1:
            # The entity's DOFs disagree about which axes it extends along,
            # so there is no well-defined action to build.
            self._closure_failures.add((entity_dim, None))
            return

        spanned_axes = spanned_axes_set.pop()
        if len(spanned_axes) != entity_dim:
            # The keys describe a different-dimensional entity than the one
            # we are trying to permute.
            self._closure_failures.add((entity_dim, None))
            return

        local_index = {dof: i for i, dof in enumerate(ent_dofs)}
        grid = np.ix_(ent_dofs, ent_dofs)

        # ``eo == 0`` is the identity permutation, already filled by the
        # orientation loop above.
        for eo, axis_perm in enumerate(sorted(permutations(range(entity_dim)))):
            if eo == 0:
                continue

            transported = self._transport(keys, spanned_axes, axis_perm, key_to_index, local_index)
            if transported is None:
                self._closure_failures.add((entity_dim, eo))
                continue

            # Only the permutation's own value change is owed here; sub_mat[io]
            # already carries the reflection's. Hence the pure permutation key
            # 2**entity_dim * eo, NOT swap_key.
            value_change = self._orientation_value_change(entity, 2 ** entity_dim * eo)
            permutation_matrix = value_change * np.eye(len(ent_dofs))[transported]
            for io in range(2 ** entity_dim):
                swap_key = 2 ** entity_dim * eo + io
                if io in sub_mat and swap_key in sub_mat:
                    sub_mat[swap_key][grid] = np.matmul(sub_mat[io][grid], permutation_matrix)

    @staticmethod
    def _transport(keys, spanned_axes, axis_perm, key_to_index, local):
        """Return the DOF permutation induced by ``axis_perm``.

        ``None`` means the entity's DOFs are not closed under the permutation:
        either the permuted key does not exist at all, or it exists on a
        different entity and this local block cannot represent it.
        """
        permuted_indices = []
        for key in keys:
            # Start from the DOF's per-axis key and move only the axes this
            # entity actually spans.
            permuted_key = list(key)
            for source_pos, source_axis in enumerate(spanned_axes):
                target_axis = spanned_axes[axis_perm[source_pos]]
                permuted_key[target_axis] = key[source_axis]

            target_dof = key_to_index.get(tuple(permuted_key))
            if target_dof not in local:
                return None
            permuted_indices.append(local[target_dof])

        return permuted_indices

    def generate(self):
        dofs = [f.generate() for f in self.factors]
        ent_assocs = [f._entity_associations(dofs_f, overall=False)[0] for f, dofs_f in zip(self.factors, dofs)]
        if self.flat:
            top = self.unflat_cell.to_fiat().get_topology()
        else:
            top = self.cell.to_fiat().get_topology()
        self.entity_ids = defaultdict(dict)
        self.ent_mapping = {}
        self.entity_assocs = defaultdict(dict)
        self.dof_ids = {}
        dofs = []
        ent_counter = defaultdict(lambda: 0)
        dof_counter = 0
        for dim in top.keys():
            total_dim = sum(dim) if self.flat else dim
            ents = [ent_assoc[d].keys() for ent_assoc, d in zip(ent_assocs, dim)]
            # if total_dim not in self.entity_ids.keys():
            #     self.entity_ids[total_dim] = {}
            #     self.entity_assocs[total_dim] = {}
            self.ent_mapping[dim] = {}
            ent_list = []
            for i, ent in enumerate(list(product(*ents))):
                self.ent_mapping[dim][ent] = i + ent_counter[total_dim] if self.flat else ent
                self.entity_ids[total_dim][self.ent_mapping[dim][ent]] = []
                ent_list += [ent]
            for es in ent_list:
                e_dofs = [[d for dofs in ent_assoc[d][e].values() for d in dofs] for ent_assoc, d, e in zip(ent_assocs, dim, es)]
                new_dofs = list(product(*e_dofs))
                dofs += new_dofs
                dof_gens = "(" + "*".join([",".join(list(ent_assoc[d][e].keys())) for ent_assoc, d, e in zip(ent_assocs, dim, es)]) + ")"
                self.entity_assocs[total_dim][self.ent_mapping[dim][es]] = {dof_gens: new_dofs}
                self.entity_ids[total_dim][self.ent_mapping[dim][es]] += [i + dof_counter for i in range(len(new_dofs))]
                for d in new_dofs:
                    self.dof_ids[d] = dof_counter
                    dof_counter += 1
                ent_counter[total_dim] += 1

        return dofs

    def to_fiat(self):
        if self.flat and not self.symmetric:
            # A flattened cell's group contains axis permutations, so every
            # orientation must be available. Only an element whose DOFs are
            # closed under those permutations can supply them.
            raise NotImplementedError(
                "%r is not symmetric, so it cannot supply the axis-permuting "
                "orientations a flattened cell requires" % (self,))
        return super().to_fiat()

    def to_ufl(self):
        ufl_sub_elements = [e.to_ufl() for e in self.sub_elements]
        if self.flat:
            return FuseElement(self, self.cell.to_ufl())
        return TensorProductElement(*ufl_sub_elements, cell=self.cell.to_ufl(), triple=self)

    def __add__(self, other):
        # assert self.cell == other.cell
        assert self.spaces[0].shape == other.spaces[0].shape
        assert str(self.spaces[1]) == str(other.spaces[1])
        from fuse.enriched import EnrichedElement
        return EnrichedElement(self, other, flat=self.flat and other.flat,
                               matrices=self.apply_matrices or other.apply_matrices)

    def flatten(self):
        return TensorProductTriple(*self.factors, flat=True, symmetric=self.requested_symmetric, matrices=self.apply_matrices)

    def unflatten(self):
        return TensorProductTriple(*self.factors, flat=False, symmetric=self.requested_symmetric, matrices=self.apply_matrices)


def _measured_direction(proxy, basis):
    """What a DOF measures on an entity spanned by the rows of ``basis``, in
    the containing cell's frame: a normal for a ``"hodge"`` proxy (H(div)), the
    first tangent for a ``"flat"`` one (H(curl)).

    Raises ValueError on an entity where it measures nothing.
    """
    basis = np.asarray(basis)
    if proxy == "flat":
        return basis[0]
    if basis.shape[-1] == 1:
        return basis
    if basis.shape == (1, 2):
        return np.matmul(basis, np.array([[0, -1], [1, 0]]))
    if basis.shape == (2, 2):
        # two dimensional cross product: pad with zeros and take the z component
        padded = np.hstack([basis, np.zeros((2, 1), dtype=basis.dtype)])
        return np.cross(padded[0], padded[1])[2]
    if basis.shape == (2, 3):
        return np.cross(basis[0], basis[1])
    raise ValueError("Immersion of HDiv edges not defined in 3D")


def compute_matrix_transform(proxy, cell, o):
    dim = cell.get_spatial_dimension()
    bvs = np.array(cell.basis_vectors())
    new_bvs = np.array(cell.orient(~o).basis_vectors())
    if bvs.shape[0] != dim:
        # basis_vectors() gives one vector per non-reference vertex, which
        # only forms a square (invertible) basis for simplices (vertex
        # count == dim + 1). For non-simplex cells (e.g. a quadrilateral
        # face of a hex), the vectors from the reference vertex to its two
        # adjacent vertices (the first `dim` entries) already form a valid
        # basis; later entries are redundant (e.g. diagonals).
        bvs = bvs[:dim]
        new_bvs = new_bvs[:dim]
    basis_change = np.matmul(new_bvs, np.linalg.inv(bvs))
    # if len(ent_dofs_ids) == basis_change.shape[0]:
    #     sub_mat = basis_change
    # elif len(dof_gen_class[dim].g2.members()) == 2 and len(ent_dofs_ids) == 1:
    #     # equivalently g1 trivial
    #     sub_mat = trace.manipulate_basis(basis_change)
    # else:
    # case where value change is a restriction of the full transformation of the basis
    value_change = _measured_direction(proxy, basis_change)
    # sub_mat = np.kron((~o).matrix_form(), value_change)
    return value_change


def _hodge_normal(span):
    """Normal to the hyperplane spanned by the rows of ``span``, an
    ``(n - 1) x n`` array: ``N_i = (-1)**i det(span without column i)``.

    This is the convention ``_measured_direction`` uses for the orientation
    sign changes, extended to any dimension: ``(t_1, -t_0)`` for a single
    tangent in 2D, the cross product in 3D, and ``1`` on an interval (no
    spanning vectors). Values and orientation matrices must take normals from
    the same rule, else facets aligned with different axes disagree on sign.
    """
    span = np.asarray(span, dtype=float)
    n = span.shape[1]
    if n == 1:
        return np.ones(1)
    return np.array([(-1) ** i * np.linalg.det(np.delete(span, i, axis=1)) for i in range(n)])


def _coordinate_span(scale, axes, coords):
    """Rows ``scale[j] e_j`` for ``j`` in ``axes``, in the coordinates ``coords``."""
    return np.array([[scale[j] if c == j else 0.0 for c in coords] for j in axes],
                    dtype=float).reshape(len(axes), len(coords))


def select_fuse_transformer(proxy, element):
    """Value and orientation transformers for an H(div) (``"hodge"``) or
    H(curl) (``"flat"``) wrapper around a tensor product of any number of
    factors.

    Each factor occupies a block of the product cell's axes and carries a
    form of its own degree; the product is their wedge. A factor is
    *wrapped* when it is already an H(div)/H(curl) element (vector valued on
    its own axes) and *unwrapped* when scalar valued.

    H(curl), a 1-form: exactly one factor carries the 1-form, either wrapped
    (covariant) or an unwrapped DG interval; the others are scalar 0-forms.
    Its tangential value goes on its own axes.

    H(div), an (n-1)-form: every factor but one is an unwrapped top form
    (form degree equal to its dimension, e.g. DG); the remaining *deficient*
    factor is an unwrapped CG interval or a wrapped 2D element. The value is
    the normal flux on the deficient factor's axes. Its sign and scale come
    from ``_hodge_normal`` of the spanning vectors of the other axes, the
    same rule the orientation matrices use, so e.g. three intervals give
    ``+e_x, -e_y, +e_z``.

    Orientation: reversing an unwrapped factor that carries a top form flips
    the measured direction, so the factor matrices are multiplied by its
    ``compute_matrix_transform``. Wrapped factors account for their own
    orientations; unwrapped 0-forms change nothing.

    Returns ``(gem_transform, mat_transformer)``.
    """
    import gem
    subs = element.sub_elements
    dims = [fe.cell.get_spatial_dimension() for fe in subs]
    ks = [fe.form_degree for fe in subs]
    wrapped = [fe.pullback() != "identity" for fe in subs]
    offsets = np.cumsum([0] + dims)
    axes = [list(range(offsets[i], offsets[i + 1])) for i in range(len(subs))]
    n = int(offsets[-1])
    scale = np.ones(n)
    for fe, ax in zip(subs, axes):
        if len(ax) == 1:
            scale[ax[0]] = float(fe.cell.basis_vectors()[0][0])

    def unsupported():
        return NotImplementedError(
            "No %s transformer for factors with form degrees %s, dimensions %s, pullbacks %s"
            % ({"hodge": "H(div)", "flat": "H(curl)"}[proxy], ks, dims, [fe.pullback() for fe in subs]))

    if proxy == "flat":
        active = [i for i in range(len(subs)) if wrapped[i] or ks[i] > 0]
        if len(active) != 1:
            raise unsupported()
        a, = active
        if wrapped[a]:
            if subs[a].pullback() != "covariant Piola":
                raise unsupported()
            local = lambda v: [gem.Indexed(v, (j,)) for j in range(dims[a])]
            coeffs = [1.0] * dims[a]
            signed = []
        else:
            if (ks[a], dims[a]) != (1, 1):
                raise unsupported()
            local = lambda v: [v]
            coeffs = [scale[axes[a][0]]]
            signed = [a]
    elif proxy == "hodge":
        top = [i for i in range(len(subs)) if not wrapped[i] and ks[i] == dims[i]]
        deficient = [i for i in range(len(subs)) if i not in top]
        if len(deficient) != 1:
            raise unsupported()
        a, = deficient
        if wrapped[a] and subs[a].pullback() == "contravariant Piola":
            local = lambda v: [gem.Indexed(v, (j,)) for j in range(dims[a])]
        elif wrapped[a] and subs[a].pullback() == "covariant Piola" and dims[a] == 2:
            # The 2D Hodge star of the tangential proxy is the in-plane flux.
            local = lambda v: [gem.Indexed(v, (1,)), gem.Product(gem.Literal(-1), gem.Indexed(v, (0,)))]
        elif not wrapped[a] and (ks[a], dims[a]) == (0, 1):
            local = lambda v: [v]
        else:
            raise unsupported()
        block = axes[a]
        everything = list(range(n))
        # Normal in the product cell over the normal within the deficient
        # factor's own axes: the wrapped factor's flux is already measured
        # against the latter.
        coeffs = [_hodge_normal(_coordinate_span(scale, [j for j in everything if j != axis], everything))[axis]
                  / _hodge_normal(_coordinate_span(scale, [j for j in block if j != axis], block))[block.index(axis)]
                  for axis in block]
        signed = [i for i in top if dims[i] > 0]
    else:
        raise ValueError("Unknown proxy %r" % (proxy,))

    def gem_transform(v):
        out = [gem.Zero()] * n
        for axis, c, value in zip(axes[a], coeffs, local(v)):
            out[axis] = value if c == 1 else gem.Product(gem.Literal(c), value)
        return out

    def mat_transformer(*args):
        *sub_mats, o = args
        sign = 1.0
        for i in signed:
            sign *= np.asarray(compute_matrix_transform(proxy, subs[i].cell, o[i]), dtype=float).ravel()[0]
        return sign * reduce(np.kron, sub_mats)

    return gem_transform, mat_transformer


class HDiv(TensorProductTriple):

    def __init__(self, tensor_element):
        self.base_element = tensor_element
        self.gem_transformer, self.mat_transformer = self.select_fuse_hdiv_transformer(tensor_element)
        self.proxy = "hodge"
        super(HDiv, self).__init__(*tensor_element.factors, flat=tensor_element.flat, symmetric=tensor_element.requested_symmetric, matrices=tensor_element.apply_matrices)

    def pullback(self):
        return "contravariant Piola"

    def sobolev_space(self):
        return "HDiv"

    def get_value_shape(self):
        return (self.cell.get_spatial_dimension(),)

    def to_ufl(self):
        return HDivElement(super(HDiv, self).to_ufl(), transform=self.gem_transformer)

    def repr(self):
        return "HDiv(" + super(HDiv, self).repr() + ")"

    def select_fuse_hdiv_transformer(self, element):
        return select_fuse_transformer("hodge", element)

    def flatten(self):
        return HDiv(self.base_element.flatten())

    def unflatten(self):
        return HDiv(self.base_element.unflatten())


class HCurl(TensorProductTriple):

    def __init__(self, tensor_element):
        self.base_element = tensor_element
        self.gem_transformer, self.mat_transformer = self.select_fuse_hcurl_transformer(tensor_element)
        self.proxy = "flat"
        super(HCurl, self).__init__(*tensor_element.factors, flat=tensor_element.flat, symmetric=tensor_element.requested_symmetric, matrices=tensor_element.apply_matrices)

    def pullback(self):
        return "covariant Piola"

    def sobolev_space(self):
        return "HCurl"

    def get_value_shape(self):
        return (self.cell.get_spatial_dimension(),)

    def to_ufl(self):
        return HCurlElement(super(HCurl, self).to_ufl(), self.gem_transformer)

    def repr(self):
        return "HCurl(" + super(HCurl, self).repr() + ")"

    def select_fuse_hcurl_transformer(self, element):
        return select_fuse_transformer("flat", element)

    def flatten(self):
        return HCurl(self.base_element.flatten())

    def unflatten(self):
        return HCurl(self.base_element.unflatten())
