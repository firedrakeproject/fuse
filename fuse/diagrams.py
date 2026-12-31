"""Tikz diagrams of elements.

Each DOF is drawn as a glyph, in the style of DefElement and of the periodic
table of the finite elements:

* a point evaluation is a filled dot;
* an integral moment is a ring (a hollow dot), drawn over a translucent band
  along the edge, or a tint over the face, that it integrates over;
* a DOF that picks out a direction (a tangential or normal component, or one
  component of a vector) has an arrow from its dot or ring;
* a moment against a vector valued polynomial has a small sketch of that
  polynomial field drawn around its ring, e.g. the rotation of the curl of a
  bubble;
* a derivative evaluation is drawn by its trace, as circles around the point.

A scalar element is coloured by the dimension of the entity each DOF is
associated with. The DOFs of a vector valued element are coloured by the
component (or row) they act on, and the scalar parts of a mixed element are
drawn in black.

An element provides its glyphs through ``_glyphs()``; :func:`element_to_tikz`
places the moments and writes the tikz. Every DOF is one line of tikz whose
first coordinate is the DOF's position, and the cell's edges come first, which
``scripts/mesh_diagram.py`` relies on.
"""
from dataclasses import dataclass, replace
import numpy as np
from fuse.utils import numpy_to_str_tuple

DIM_COLOURS = {0: "blue", 1: "red", 2: "green", 3: "black"}
COMP_COLOURS = ("blue", "red", "green", "orange", "violet", "cyan")
SCALAR_COLOUR = "black"
SUPPORT_COLOUR = "gray"

ARROW = "-{Stealth[length=3mm, width=2mm]}"
SKETCH_ARROW = "-{Stealth[length=1.5mm, width=1.2mm]}"
DOT_RADIUS = "2pt"
RING_RADIUS = "2.5pt"
# positions of the moments on an entity, as a fraction of the way from its
# centre to its boundary
FACE_SPREAD = 0.45
# the sketch of a moment's kernel: its samples around the entity centre, and
# the size it is drawn at around the ring (both in reference units)
SKETCH_SAMPLES = 6
SKETCH_SAMPLE_RADIUS = 0.3
SKETCH_RADIUS = 0.13
SKETCH_LENGTH = 0.11


def component_colour(i):
    return COMP_COLOURS[i % len(COMP_COLOURS)]


@dataclass
class Glyph:
    """One DOF to draw, in reference coordinates.

    :param: entity: hashable key of the entity the DOF is associated with.
    :param: entity_dim: the dimension of that entity.
    :param: moment: whether the DOF is an integral moment.
    :param: coord: the position, or None for a moment still to be placed.
    :param: direction: the direction of its arrow, or None.
    :param: action: the kernel action that carries ``direction`` onto a
        physical cell, or None to leave it unchanged.
    :param: slot: glyphs on one entity with equal slots share a position.
    :param: support: reference vertices of the entity a moment integrates over,
        in cyclic order, or None to mark nothing.
    :param: centre: reference centre of the entity.
    :param: sketch: the moment's vector valued kernel, a function of the
        reference coordinates, or None.
    :param: trace: the derivative trace drawing the DOF, or None.
    :param: trace_entity: the entity the trace is taken on.
    :param: dof_entity: the entity the DOF is defined on, used to place it.
    """
    entity: object
    entity_dim: int
    moment: bool
    colour: str
    slot: object
    coord: object = None
    direction: object = None
    action: object = None
    support: object = None
    centre: object = None
    sketch: object = None
    trace: object = None
    trace_entity: object = None
    dof_entity: object = None

    def copy(self, **changes):
        return replace(self, **changes)


def place_moments(glyphs, position):
    """Give each moment without a position its place on its entity.

    The slots on an entity are spread across it, in the order they are first
    met; ``position(glyph, index, count)`` gives the reference coordinate of
    slot ``index`` of ``count`` on the glyph's entity.
    """
    slots = {}
    for g in glyphs:
        if g.coord is None:
            entity_slots = slots.setdefault(g.entity, [])
            if g.slot not in entity_slots:
                entity_slots.append(g.slot)
    for g in glyphs:
        if g.coord is None:
            entity_slots = slots[g.entity]
            g.coord = np.asarray(position(g, entity_slots.index(g.slot), len(entity_slots)), dtype=float)
    return glyphs


def spread(count, endpoints=False):
    """Parameters in [-1, 1] for ``count`` points spread symmetrically."""
    if count == 1:
        return np.zeros(1)
    if endpoints:
        return np.linspace(-1, 1, count)
    return np.linspace(-1, 1, count + 2)[1:-1]


def _tikz_point(x, scale):
    return numpy_to_str_tuple(x, scale)


def _supports(glyphs, phi, scale):
    """Commands marking the entities the moments integrate over."""
    colours = {}
    order = []
    for g in glyphs:
        if g.moment and g.support is not None:
            key = g.entity
            if key not in colours:
                colours[key] = (set(), g)
                order.append(key)
            colours[key][0].add(g.colour)
    commands = []
    for key in order:
        cols, g = colours[key]
        colour = cols.pop() if len(cols) == 1 else SUPPORT_COLOUR
        pts = [np.asarray(v, dtype=float) for v in g.support]
        centre = np.mean(pts, axis=0)
        if phi is not None:
            pts = [phi(p) for p in pts]
            centre = phi(centre)
        path = " -- ".join(_tikz_point(p, scale) for p in pts)
        # the centre comes first, so that a mesh drawing can tell which
        # entity the mark belongs to
        if len(pts) == 2:
            commands.append(f"\\path {_tikz_point(centre, scale)}; "
                            f"\\draw[{colour}, opacity=0.25, line width=5pt, line cap=round] {path};")
        else:
            commands.append(f"\\path {_tikz_point(centre, scale)}; "
                            f"\\fill[{colour}, opacity=0.1] {path} -- cycle;")
    return commands


def _sketch(g, pos, phi, jac, scale):
    """Small arrows of the moment's kernel field, around its ring."""
    centre = np.asarray(g.centre if g.centre is not None else g.coord, dtype=float)
    dim = len(centre)
    if dim != 2:
        return []
    angles = 2*np.pi*np.arange(SKETCH_SAMPLES)/SKETCH_SAMPLES
    units = [np.array([np.cos(a), np.sin(a)]) for a in angles]
    values = [np.asarray(g.sketch(*(centre + SKETCH_SAMPLE_RADIUS*u)), dtype=float).reshape(-1) for u in units]
    if jac is not None:
        J = jac(g.coord)
        values = [_push(g.action, J, v) for v in values]
    biggest = max(np.linalg.norm(v) for v in values)
    if biggest == 0:
        return []
    commands = []
    for u, v in zip(units, values):
        start = np.asarray(pos, dtype=float) + SKETCH_RADIUS*u
        step = SKETCH_LENGTH*v/biggest
        commands.append(f"\\draw[{g.colour}, line width=0.6pt, {SKETCH_ARROW}] "
                        f"{_tikz_point(start - step/2, scale)} -- {_tikz_point(start + step/2, scale)};")
    return commands


def _push(action, J, v):
    if action is None:
        return np.asarray(v, dtype=float)
    try:
        return action.push_direction(J, v)
    except NotImplementedError:
        return np.asarray(v, dtype=float)


def glyph_to_tikz(g, scale, phi=None, jac=None, arrow_scale=0.25):
    """The tikz drawing a placed glyph, as one line starting at its position."""
    pos = np.asarray(g.coord, dtype=float)
    direction = None if g.direction is None else np.asarray(g.direction, dtype=float)
    if phi is not None:
        if direction is not None:
            direction = _push(g.action, jac(g.coord), direction)
        pos = np.asarray(phi(g.coord), dtype=float)
    p = _tikz_point(pos, scale)
    if g.trace is not None:
        return g.trace.to_tikz(pos, g.trace_entity, scale, g.colour)
    commands = []
    if direction is not None:
        end = pos + arrow_scale*direction
        commands.append(f"\\draw[thick, {g.colour}, {ARROW}] {p} -- {_tikz_point(end, scale)};")
    if g.moment:
        commands.append(f"\\filldraw[fill=white, draw={g.colour}, thick] {p} circle ({RING_RADIUS});")
        if g.sketch is not None:
            commands += _sketch(g, pos, phi, jac, scale)
    elif direction is None:
        commands.append(f"\\filldraw[{g.colour}] {p} circle ({DOT_RADIUS});")
    else:
        # the dot is drawn smaller under an arrow, so that the arrows of the
        # components evaluated at one point stay visible
        commands.append(f"\\filldraw[{g.colour}] {p} circle (1.2pt);")
    return " ".join(commands)


def element_to_tikz(cell, glyphs, show=True, scale=3, vertices=None, arrow_scale=0.25,
                    orientation_pos=0.5, mark_supports=True):
    """Tikz code drawing ``cell`` and the DOF ``glyphs`` on it.

    :param: vertices: (Optional) physical vertex coordinates, ordered to match
        ``cell.ordered_vertex_coords()``. The diagram is then drawn on these
        vertices through the cell's map from :meth:`Point.physical_map`, with DOF
        directions carried onto the physical cell by the kernels' actions.
    :param: orientation_pos: where along each edge, from 0 to 1, its
        orientation is marked.
    :param: mark_supports: mark the entities the moments integrate over.
    """
    commands = ['\\begin{tikzpicture}'] if show else []
    phi = jac = None
    if vertices is not None:
        phi, jac = cell.physical_map(vertices)
    # on physical vertices the cells are drawn as part of a mesh, where the
    # reference edge orientations of neighbouring cells need not agree
    commands += cell.to_tikz(show=False, scale=scale, coord_transform=phi,
                             orientation=vertices is None, orientation_pos=orientation_pos)
    if mark_supports:
        commands += _supports(glyphs, phi, scale)
    commands += [glyph_to_tikz(g, scale, phi, jac, arrow_scale) for g in glyphs]
    if show:
        commands += ['\\end{tikzpicture}']
        return "\n".join(commands)
    return commands
