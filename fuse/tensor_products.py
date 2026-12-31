from fuse.triples import ElementTriple
from fuse.diagrams import Glyph, DIM_COLOURS, spread
from fuse.cells import TensorProductPoint
from fuse.actions import FormAction
from fuse.dof import DeltaPairing, L2Pairing, FuseFunction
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


def _box_corners(ranges):
    """The corners, in cyclic order, of the box with the given ranges along each
    axis, where only the axes with a nonzero range span it."""
    spanned = [i for i, (lo, hi) in enumerate(ranges) if hi > lo]
    corners = []
    for signs in [(0, 0), (1, 0), (1, 1), (0, 1)][:2 ** len(spanned)]:
        x = [lo for lo, hi in ranges]
        for axis, sgn in zip(spanned, signs):
            x[axis] = ranges[axis][sgn]
        corners.append(tuple(x))
    return corners


class TensorProductTriple(ElementTriple):

    # Axis permutations the DOF set is not closed under, recorded by
    # _fill_axis_permutations and read by _resolve_symmetry.
    _closure_failures = frozenset()

    def __init__(self, *factors, flat=False, symmetric=None, matrices=True):
        if len(factors) < 2:
            raise ValueError("Cannot create a tensor product with fewer than 2 factors")
        self.factors = factors
        # The product's own kernel action, induced by lifting each factor's
        # action through its injection into the product cell. None when the
        # product is scalar valued.
        self.product_action = _product_action(self.factors)
        if self.product_action is None:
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

        self.proxy = None if self.product_action is None else self.product_action.proxy
        self.gem_transformer = None if self.product_action is None else _lifted_value_transform(self.factors)
        self.apply_matrices = matrices
        if self.apply_matrices:
            self.setup_matrices()

        self.pure_perm = not matrices

    @property
    def sub_elements(self):
        return self.factors

    def _dimension(self):
        return sum(f.cell.get_spatial_dimension() for f in self.factors)

    def pullback(self):
        if getattr(self, "product_action", None) is not None:
            return self.product_action.pullback(self._dimension())
        return self._pullback

    def get_value_shape(self):
        if getattr(self, "product_action", None) is not None:
            return (self._dimension(),)
        return super().get_value_shape()

    @property
    def base_element(self):
        """The product before its values are lifted: what FInAT tabulates
        inside the H(div)/H(curl) wrapper. A scalar product is its own base."""
        if getattr(self, "product_action", None) is None:
            return self
        return _UnliftedProduct(self)

    def to_ufl(self):
        ufl_sub_elements = [e.to_ufl() for e in self.sub_elements]
        if self.flat:
            element = FuseElement(self, self.cell.to_ufl())
        else:
            element = TensorProductElement(*ufl_sub_elements, cell=self.cell.to_ufl(), triple=self)
        if getattr(self, "product_action", None) is None:
            return element
        if self.proxy == "hodge":
            return HDivElement(element, transform=self.gem_transformer)
        return HCurlElement(element, self.gem_transformer)

    def sobolev_space(self):
        if getattr(self, "product_action", None) is not None:
            return self.product_action.sobolev_space(self._dimension())[0]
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
                        # Lifted DOFs transform as their factors do (the
                        # factor actions already carry any change of value),
                        # so the product's matrix is the Kronecker product.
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

    def _drawn_cell(self):
        """The cell a diagram is drawn on: the flattened cell, whose vertices
        have the coordinates of the products of the factors' vertices."""
        return self.cell if self.flat else self.cell.flatten()

    def _glyphs(self):
        """A :class:`~fuse.diagrams.Glyph` for each DOF, a tuple of factor DOFs.

        Each factor gives the DOF's coordinate along its axis, with moments
        sharing a factor entity spread across it. DOFs on entities below the
        cell are drawn as arrows: along the axes of the factors carrying a
        1-form for a flat (tangential) action, along the other axes for a hodge
        (normal) action. A moment integrates over the box spanned by its
        factors' moment entities, which is marked.
        """
        dofs = self.generate()
        moments = defaultdict(list)
        for dof in dofs:
            for axis, d in enumerate(dof):
                if isinstance(d.pairing, L2Pairing):
                    group = moments[(axis, d.cell_defined_on.id)]
                    if not any(d is other for other in group):
                        group.append(d)

        identity = FuseFunction(lambda *x: x)
        glyphs = []
        for dof in dofs:
            coord, flat, hodge, action, ranges = [], [], [], None, []
            for axis, d in enumerate(dof):
                lo, hi = sorted(v[0] for v in d.cell.vertices(return_coords=True))
                if isinstance(d.pairing, DeltaPairing):
                    x = d.eval(identity, trace=False)[0]
                    ranges.append((x, x))
                else:
                    group = moments[(axis, d.cell_defined_on.id)]
                    index = next(i for i, other in enumerate(group) if other is d)
                    x = (lo + hi) / 2 + spread(len(group))[index] * (hi - lo) / 2
                    if d.cell_defined_on.dimension > 0:
                        ranges.append((lo, hi))
                    else:
                        ranges.append((x, x))
                coord.append(x)
                a = d.lifted_action()
                if a.k >= 1 and a.proxy in ("flat", "hodge"):
                    (flat if a.proxy == "flat" else hodge).append(axis)
                    action = a
            entity_dim = sum(d.cell_defined_on.dimension for d in dof)
            direction = None
            if entity_dim < len(dof) and action is not None:
                axes = flat if flat else [i for i in range(len(dof)) if i not in hodge]
                direction = np.zeros(len(dof))
                direction[axes] = 1.0
            moment = any(isinstance(d.pairing, L2Pairing) for d in dof)
            g = Glyph(entity=tuple(d.cell_defined_on.id for d in dof), entity_dim=entity_dim,
                      moment=moment, colour=DIM_COLOURS[entity_dim], slot=None,
                      coord=np.array(coord, dtype=float), direction=direction,
                      action=action if direction is not None else None)
            if moment and 0 < entity_dim < 3:
                g.support = _box_corners(ranges)
            glyphs.append(g)
        return glyphs

    def _placed_glyphs(self):
        # the factors place every DOF
        return self._glyphs()

    def to_fiat(self):
        if self.flat and not self.symmetric:
            # A flattened cell's group contains axis permutations, so every
            # orientation must be available. Only an element whose DOFs are
            # closed under those permutations can supply them.
            raise NotImplementedError(
                "%r is not symmetric, so it cannot supply the axis-permuting "
                "orientations a flattened cell requires" % (self,))
        return super().to_fiat()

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

    def _to_dict(self):
        # Rebuilt from its factors. The serialiser keeps a factor shared between
        # axes a single object, which resolving axis permutations relies on.
        return {"factors": list(self.factors), "flat": self.flat,
                "symmetric": self.requested_symmetric, "matrices": self.apply_matrices}

    def dict_id(self):
        return "TensorProductTriple"

    def _from_dict(o_dict):
        return TensorProductTriple(*o_dict["factors"], flat=o_dict["flat"],
                                   symmetric=o_dict["symmetric"], matrices=o_dict["matrices"])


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


def _factor_form(factor):
    """The resolved kernel action of a factor's DOFs, as ``(k, proxy)``.

    Every DOF of a factor must carry the same action. Vector valued factors
    (rank 1 kernels, e.g. an H(div) element on a quadrilateral used to build
    an extruded hexahedral element) are not supported yet: lifting them needs
    the Hodge star of the factor's own proxy as well as the injection.
    """
    if factor.get_value_shape() != ():
        raise NotImplementedError(
            "Lifting a vector valued tensor product factor (e.g. an extruded hexahedral "
            "H(div)/H(curl) element) is not implemented")
    if isinstance(factor, TensorProductTriple):
        # A scalar product used as a factor (e.g. Q1 on a quadrilateral):
        # its own factors' forms wedge to a form of the summed degree, and
        # being scalar valued none of them asked for a vector proxy.
        forms = {_factor_form(f) for f in factor.sub_elements} if not hasattr(factor, "factors") \
            else {(sum(k for k, _ in map(_factor_form, factor.factors)), "scalar")}
        if len(forms) != 1:
            raise NotImplementedError(f"Tensor product factor {factor!r} mixes kernel actions {forms}")
        return forms.pop()
    actions = {dof.lifted_action() for dof in factor.generate()}
    if len(actions) != 1:
        raise NotImplementedError(f"Tensor product factor {factor!r} mixes kernel actions {actions}")
    action, = actions
    if not isinstance(action, FormAction):
        raise NotImplementedError(f"Cannot lift the kernel action {action!r} of a tensor product factor")
    return action.k, action.proxy


def _product_action(factors):
    """The kernel action of a tensor product, induced by its factors'.

    Each factor's action lifted through its injection into the product cell
    gives a form of degree ``k_i`` on the factor's axes; the product is their
    wedge, a form of degree ``sum(k_i)``. A factor whose proxy is ``"flat"``
    or ``"hodge"`` asks for the product to be identified with a vector that
    way, giving an H(curl) or H(div) element; all such factors must agree.
    Returns None for a scalar valued product (only 0-forms and scalar
    proxies).
    """
    forms = [_factor_form(f) for f in factors]
    proxies = {proxy for k, proxy in forms if k > 0 and proxy != "scalar"}
    if not proxies:
        return None
    if len(proxies) > 1:
        raise ValueError(f"Tensor product factors ask for different proxies {sorted(proxies)}")
    proxy, = proxies
    k = sum(k for k, _ in forms)
    n = sum(f.cell.get_spatial_dimension() for f in factors)
    if not ((proxy == "flat" and k == 1) or (proxy == "hodge" and k == n - 1)):
        raise ValueError(f"The factors' forms wedge to a {k}-form, which a {proxy} proxy "
                         f"cannot represent in {n} dimensions")
    return FormAction(k, proxy)


def _hodge_normal(span):
    """Normal to the hyperplane spanned by the rows of ``span``, an
    ``(n - 1) x n`` array: ``N_i = (-1)**i det(span without column i)``.

    This is the convention ``_measured_direction`` and ``FormAction``'s lift
    use, extended to any dimension: ``(t_1, -t_0)`` for a single tangent in
    2D, the cross product in 3D, and ``1`` on an interval (no spanning
    vectors). Values and orientation matrices must take normals from the same
    rule, else facets aligned with different axes disagree on sign.
    """
    span = np.asarray(span, dtype=float)
    n = span.shape[1]
    if n == 1:
        return np.ones(1)
    return np.array([(-1) ** i * np.linalg.det(np.delete(span, i, axis=1)) for i in range(n)])


def _lifted_value_transform(factors):
    """The value of a lifted tensor product of scalar valued factors.

    Lifting a factor through its injection ``iota`` maps a 0-form to itself
    and a 1-form ``v`` on an interval to ``v (D iota)``, i.e. ``v dx_j`` on
    the factor's axis ``j``. The product is the wedge of the lifted forms:

    * H(curl) (a 1-form, ``"flat"``): one factor carries ``dx_j``, so the
      value is ``v e_j`` scaled by that interval's basis vector;
    * H(div) (an (n-1)-form, ``"hodge"``): every axis but ``j`` carries a
      1-form, and ``*(dx_0 ^ ... (no j) ... ^ dx_{n-1})`` is the normal
      ``_hodge_normal`` gives for the spanning vectors of the other axes,
      e.g. ``+e_x, -e_y, +e_z`` for three intervals.

    Returns the gem transform taking the scalar product value to the vector.
    """
    import gem
    forms = [_factor_form(f) for f in factors]
    proxy = _product_action(factors).proxy
    n = len(factors)
    if any(f.cell.get_spatial_dimension() != 1 for f in factors):
        raise NotImplementedError("Lifting tensor products of factors that are not intervals is not implemented")
    scale = np.array([float(f.cell.basis_vectors()[0][0]) for f in factors])
    if proxy == "flat":
        j, = [i for i, (k, _) in enumerate(forms) if k == 1]
        value = scale[j]
    else:
        j, = [i for i, (k, _) in enumerate(forms) if k == 0]
        others = [i for i in range(n) if i != j]
        span = np.array([[scale[i] if c == i else 0.0 for c in range(n)] for i in others]).reshape(len(others), n)
        value = _hodge_normal(span)[j]

    def transform(v):
        out = [gem.Zero()] * n
        out[j] = v if value == 1 else gem.Product(gem.Literal(value), v)
        return out

    return transform


class _UnliftedProduct:
    """A lifted tensor product seen before its values are lifted, for FInAT to
    tabulate inside the H(div)/H(curl) wrapper."""

    def __init__(self, triple):
        self.triple = triple

    def to_ufl(self):
        triple = self.triple
        return TensorProductElement(*[f.to_ufl() for f in triple.factors],
                                    cell=triple.cell.to_ufl(), triple=triple)
