from __future__ import annotations

import argparse
import math
import posixpath
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree

Vec3 = tuple[float, float, float]
Triangle = tuple[int, int, int]
ResourceKey = tuple[str, str]
Matrix3x4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

MODEL_CONTENT_TYPE = "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"
IDENTITY: Matrix3x4 = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
)
UNIT_TO_MM = {
    "micron": 0.001,
    "millimeter": 1.0,
    "centimeter": 10.0,
    "inch": 25.4,
    "foot": 304.8,
    "meter": 1000.0,
}


@dataclass(frozen=True)
class ComponentRef:
    model_part: str
    object_id: str
    transform: Matrix3x4


@dataclass(frozen=True)
class ObjectResource:
    model_part: str
    object_id: str
    vertices: tuple[Vec3, ...]
    triangles: tuple[Triangle, ...]
    components: tuple[ComponentRef, ...]


@dataclass(frozen=True)
class Mesh:
    vertices: tuple[Vec3, ...]
    triangles: tuple[Triangle, ...]
    source: Path
    model_part: str
    unit: str

    @property
    def bounds(self) -> tuple[Vec3, Vec3]:
        if not self.vertices:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

        xs = [vertex[0] for vertex in self.vertices]
        ys = [vertex[1] for vertex in self.vertices]
        zs = [vertex[2] for vertex in self.vertices]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    @property
    def center(self) -> Vec3:
        mins, maxs = self.bounds
        return (
            (mins[0] + maxs[0]) * 0.5,
            (mins[1] + maxs[1]) * 0.5,
            (mins[2] + maxs[2]) * 0.5,
        )

    @property
    def max_extent(self) -> float:
        mins, maxs = self.bounds
        return max(maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2], 1.0)


def load_3mf(path: Path) -> Mesh:
    """Load mesh geometry from a 3MF package.

    The loader supports the common 3MF core shape: resource objects with meshes,
    build items, object components, and affine transforms. Materials and textures
    are intentionally ignored because the viewer renders a neutral lit model.
    """
    path = path.expanduser().resolve()
    with zipfile.ZipFile(path) as package:
        model_part = _find_model_part(package)
        model_roots = _load_model_roots(package, model_part)

    root = model_roots[model_part]

    unit = root.attrib.get("unit", "millimeter").strip() or "millimeter"
    unit_scale = UNIT_TO_MM.get(unit.lower(), 1.0)

    objects: dict[ResourceKey, ObjectResource] = {}
    for part_name, part_root in model_roots.items():
        resources = _first_child(part_root, "resources")
        if resources is None:
            continue
        objects.update(_parse_objects(resources, part_name))

    if not objects:
        raise ValueError("3MF model contains no mesh objects")

    build_items = _parse_build(root, model_part)
    vertices: list[Vec3] = []
    triangles: list[Triangle] = []

    if build_items:
        for object_key, transform in build_items:
            _append_object_mesh(
                object_key,
                transform,
                objects,
                vertices,
                triangles,
                stack=[],
            )
    else:
        for object_key in objects:
            if object_key[0] != model_part:
                continue
            _append_object_mesh(
                object_key,
                IDENTITY,
                objects,
                vertices,
                triangles,
                stack=[],
            )

    if not triangles:
        raise ValueError("3MF model contains no triangles to display")

    scaled_vertices = tuple(_scale_vertex(vertex, unit_scale) for vertex in vertices)
    return Mesh(
        vertices=scaled_vertices,
        triangles=tuple(triangles),
        source=path,
        model_part=model_part,
        unit=unit,
    )


def run_viewer(
    mesh: Mesh,
    *,
    width: int,
    height: int,
    rotation_speed: float,
    wireframe: bool,
    cull_faces: bool,
    show_axes: bool,
) -> None:
    import pygame
    from OpenGL.GL import (
        GL_AMBIENT_AND_DIFFUSE,
        GL_COLOR_BUFFER_BIT,
        GL_COLOR_MATERIAL,
        GL_CULL_FACE,
        GL_DEPTH_BUFFER_BIT,
        GL_DEPTH_TEST,
        GL_DIFFUSE,
        GL_FILL,
        GL_FLAT,
        GL_FRONT_AND_BACK,
        GL_LIGHT0,
        GL_LIGHTING,
        GL_LINE,
        GL_MODELVIEW,
        GL_POSITION,
        GL_PROJECTION,
        glCallList,
        glClear,
        glClearColor,
        glColor3f,
        glColorMaterial,
        glDeleteLists,
        glDisable,
        glEnable,
        glLightfv,
        glLoadIdentity,
        glMatrixMode,
        glPolygonMode,
        glRotatef,
        glScalef,
        glShadeModel,
        glTranslatef,
        glViewport,
    )
    from OpenGL.GLU import gluPerspective

    pygame.init()
    pygame.display.set_mode((width, height), pygame.DOUBLEBUF | pygame.OPENGL | pygame.RESIZABLE)
    pygame.display.set_caption(
        f"{mesh.source.name} - 3MF viewer "
        "(Space pause, drag rotate, wheel zoom, R reset, Esc quit)"
    )

    center = mesh.center
    model_scale = 2.8 / mesh.max_extent
    zoom = 1.0
    auto_angle = 0.0
    manual_yaw = 0.0
    manual_pitch = -18.0
    paused = False
    dragging = False
    last_mouse: tuple[int, int] | None = None

    def configure_projection(view_width: int, view_height: int) -> None:
        aspect = max(view_width, 1) / max(view_height, 1)
        glViewport(0, 0, view_width, view_height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, aspect, 0.01, 1000.0)
        glMatrixMode(GL_MODELVIEW)

    glEnable(GL_DEPTH_TEST)
    if cull_faces:
        glEnable(GL_CULL_FACE)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glShadeModel(GL_FLAT)
    glLightfv(GL_LIGHT0, GL_POSITION, (4.0, 5.0, 8.0, 1.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.95, 0.95, 0.9, 1.0))
    glClearColor(0.04, 0.045, 0.05, 1.0)
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if wireframe else GL_FILL)
    configure_projection(width, height)

    display_list = _build_display_list(mesh)
    clock = pygame.time.Clock()
    running = True

    try:
        while running:
            delta_seconds = clock.tick(60) / 1000.0
            if not paused:
                auto_angle = (auto_angle + rotation_speed * delta_seconds) % 360.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    configure_projection(event.w, event.h)
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        auto_angle = 0.0
                        manual_yaw = 0.0
                        manual_pitch = -18.0
                        zoom = 1.0
                    elif event.key == pygame.K_LEFT:
                        manual_yaw -= 8.0
                    elif event.key == pygame.K_RIGHT:
                        manual_yaw += 8.0
                    elif event.key == pygame.K_UP:
                        manual_pitch -= 8.0
                    elif event.key == pygame.K_DOWN:
                        manual_pitch += 8.0
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        dragging = True
                        last_mouse = event.pos
                    elif event.button == 4:
                        zoom = max(0.25, zoom * 0.9)
                    elif event.button == 5:
                        zoom = min(5.0, zoom * 1.1)
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        dragging = False
                        last_mouse = None
                elif event.type == pygame.MOUSEMOTION and dragging and last_mouse is not None:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    manual_yaw += dx * 0.4
                    manual_pitch += dy * 0.4
                    last_mouse = event.pos

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glLoadIdentity()
            glTranslatef(0.0, 0.0, -6.0 * zoom)
            glRotatef(manual_pitch, 1.0, 0.0, 0.0)
            glRotatef(auto_angle + manual_yaw, 0.0, 1.0, 0.0)
            glScalef(model_scale, model_scale, model_scale)
            glTranslatef(-center[0], -center[1], -center[2])
            glColor3f(0.95, 0.72, 0.22)
            glCallList(display_list)

            if show_axes:
                _draw_axes(mesh)

            pygame.display.flip()
    finally:
        glDeleteLists(display_list, 1)
        pygame.quit()


def _build_display_list(mesh: Mesh) -> int:
    from OpenGL.GL import GL_COMPILE, GL_TRIANGLES, glBegin, glEnd, glEndList, glGenLists, glNewList
    from OpenGL.GL import glNormal3f, glVertex3f

    display_list = glGenLists(1)
    glNewList(display_list, GL_COMPILE)
    glBegin(GL_TRIANGLES)
    for triangle in mesh.triangles:
        a, b, c = (mesh.vertices[index] for index in triangle)
        normal = _face_normal(a, b, c)
        glNormal3f(*normal)
        glVertex3f(*a)
        glVertex3f(*b)
        glVertex3f(*c)
    glEnd()
    glEndList()
    return display_list


def _draw_axes(mesh: Mesh) -> None:
    from OpenGL.GL import GL_LIGHTING, GL_LINES, glBegin, glColor3f, glDisable, glEnable, glEnd, glLineWidth
    from OpenGL.GL import glVertex3f

    mins, _ = mesh.bounds
    origin = mins
    length = mesh.max_extent * 0.35
    glDisable(GL_LIGHTING)
    glLineWidth(2.0)
    glBegin(GL_LINES)
    glColor3f(0.9, 0.2, 0.2)
    glVertex3f(*origin)
    glVertex3f(origin[0] + length, origin[1], origin[2])
    glColor3f(0.2, 0.85, 0.25)
    glVertex3f(*origin)
    glVertex3f(origin[0], origin[1] + length, origin[2])
    glColor3f(0.25, 0.45, 1.0)
    glVertex3f(*origin)
    glVertex3f(origin[0], origin[1], origin[2] + length)
    glEnd()
    glEnable(GL_LIGHTING)


def _find_model_part(package: zipfile.ZipFile) -> str:
    names = set(package.namelist())
    if "[Content_Types].xml" in names:
        try:
            root = ElementTree.fromstring(package.read("[Content_Types].xml"))
        except ElementTree.ParseError:
            root = None
        if root is not None:
            for override in _iter_descendants(root, "Override"):
                content_type = override.attrib.get("ContentType", "").lower()
                part_name = override.attrib.get("PartName", "")
                if content_type == MODEL_CONTENT_TYPE and part_name:
                    candidate = part_name.lstrip("/")
                    if candidate in names:
                        return candidate

    if "_rels/.rels" in names:
        try:
            root = ElementTree.fromstring(package.read("_rels/.rels"))
        except ElementTree.ParseError:
            root = None
        if root is not None:
            for relationship in _iter_descendants(root, "Relationship"):
                rel_type = relationship.attrib.get("Type", "").lower()
                target = relationship.attrib.get("Target", "")
                if "3dmodel" in rel_type and target:
                    candidate = _normalize_part_name(target)
                    if candidate in names:
                        return candidate

    candidates = sorted(name for name in names if name.lower().endswith(".model"))
    for preferred in ("3D/3dmodel.model", "3d/3dmodel.model"):
        if preferred in names:
            return preferred
    if candidates:
        return candidates[0]

    raise ValueError("3MF package does not contain a .model part")


def _load_model_roots(
    package: zipfile.ZipFile,
    main_model_part: str,
) -> dict[str, ElementTree.Element]:
    model_parts = sorted(name for name in package.namelist() if name.lower().endswith(".model"))
    if main_model_part in model_parts:
        model_parts.remove(main_model_part)
    model_parts.insert(0, main_model_part)

    roots: dict[str, ElementTree.Element] = {}
    for model_part in model_parts:
        roots[model_part] = ElementTree.fromstring(package.read(model_part))
    return roots


def _normalize_part_name(target: str, base_part: str | None = None) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    if base_part is None:
        return posixpath.normpath(target).lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(base_part), target)).lstrip("/")


def _parse_objects(resources: ElementTree.Element, model_part: str) -> dict[ResourceKey, ObjectResource]:
    objects: dict[ResourceKey, ObjectResource] = {}
    for object_element in _children(resources, "object"):
        object_id = object_element.attrib.get("id")
        if not object_id:
            continue

        mesh = _first_child(object_element, "mesh")
        vertices: tuple[Vec3, ...] = ()
        triangles: tuple[Triangle, ...] = ()
        if mesh is not None:
            vertices = tuple(_parse_vertices(mesh, object_id))
            triangles = tuple(_parse_triangles(mesh, object_id, len(vertices)))

        components = tuple(_parse_components(object_element, model_part))
        objects[(model_part, object_id)] = ObjectResource(
            model_part=model_part,
            object_id=object_id,
            vertices=vertices,
            triangles=triangles,
            components=components,
        )
    return objects


def _parse_vertices(mesh: ElementTree.Element, object_id: str) -> Iterable[Vec3]:
    vertices_element = _first_child(mesh, "vertices")
    if vertices_element is None:
        return

    for vertex in _children(vertices_element, "vertex"):
        try:
            yield (
                float(vertex.attrib["x"]),
                float(vertex.attrib["y"]),
                float(vertex.attrib["z"]),
            )
        except KeyError as error:
            raise ValueError(f"object {object_id} has a vertex missing {error.args[0]!r}") from error
        except ValueError as error:
            raise ValueError(f"object {object_id} has a vertex with a non-numeric coordinate") from error


def _parse_triangles(
    mesh: ElementTree.Element,
    object_id: str,
    vertex_count: int,
) -> Iterable[Triangle]:
    triangles_element = _first_child(mesh, "triangles")
    if triangles_element is None:
        return

    for triangle in _children(triangles_element, "triangle"):
        try:
            face = (
                int(triangle.attrib["v1"]),
                int(triangle.attrib["v2"]),
                int(triangle.attrib["v3"]),
            )
        except KeyError as error:
            raise ValueError(f"object {object_id} has a triangle missing {error.args[0]!r}") from error
        except ValueError as error:
            raise ValueError(f"object {object_id} has a triangle with a non-integer vertex index") from error

        if any(index < 0 or index >= vertex_count for index in face):
            raise ValueError(f"object {object_id} has a triangle with an out-of-range vertex index")
        yield face


def _parse_components(object_element: ElementTree.Element, model_part: str) -> Iterable[ComponentRef]:
    components_element = _first_child(object_element, "components")
    if components_element is None:
        return

    for component in _children(components_element, "component"):
        object_id = component.attrib.get("objectid")
        if not object_id:
            continue
        component_path = _attribute_by_local_name(component, "path")
        yield ComponentRef(
            model_part=_normalize_part_name(component_path, model_part) if component_path else model_part,
            object_id=object_id,
            transform=_parse_transform(component.attrib.get("transform")),
        )


def _parse_build(root: ElementTree.Element, model_part: str) -> list[tuple[ResourceKey, Matrix3x4]]:
    build = _first_child(root, "build")
    if build is None:
        return []

    items: list[tuple[ResourceKey, Matrix3x4]] = []
    for item in _children(build, "item"):
        object_id = item.attrib.get("objectid")
        if not object_id:
            continue
        items.append(((model_part, object_id), _parse_transform(item.attrib.get("transform"))))
    return items


def _append_object_mesh(
    object_key: ResourceKey,
    transform: Matrix3x4,
    objects: dict[ResourceKey, ObjectResource],
    vertices: list[Vec3],
    triangles: list[Triangle],
    stack: list[ResourceKey],
) -> None:
    if object_key in stack:
        cycle = " -> ".join(_format_resource_key(key) for key in [*stack, object_key])
        raise ValueError(f"component cycle found in 3MF objects: {cycle}")

    resource = objects.get(object_key)
    if resource is None:
        raise ValueError(f"3MF references missing object {_format_resource_key(object_key)}")

    if resource.vertices and resource.triangles:
        offset = len(vertices)
        vertices.extend(_apply_transform(transform, vertex) for vertex in resource.vertices)
        triangles.extend((a + offset, b + offset, c + offset) for a, b, c in resource.triangles)

    for component in resource.components:
        _append_object_mesh(
            (component.model_part, component.object_id),
            _compose_transform(transform, component.transform),
            objects,
            vertices,
            triangles,
            stack=[*stack, object_key],
        )


def _format_resource_key(key: ResourceKey) -> str:
    model_part, object_id = key
    return f"{model_part}#{object_id}"


def _parse_transform(value: str | None) -> Matrix3x4:
    if not value:
        return IDENTITY

    parts = value.replace(",", " ").split()
    if len(parts) != 12:
        raise ValueError(f"3MF transform must have 12 numbers, got {len(parts)}")

    try:
        numbers = [float(part) for part in parts]
    except ValueError as error:
        raise ValueError("3MF transform contains a non-numeric value") from error

    # 3MF stores affine matrices as row-major m00 m01 m02 ... m30 m31 m32.
    # Convert to the column-vector-friendly layout used by _apply_transform.
    return (
        (numbers[0], numbers[3], numbers[6], numbers[9]),
        (numbers[1], numbers[4], numbers[7], numbers[10]),
        (numbers[2], numbers[5], numbers[8], numbers[11]),
    )


def _compose_transform(parent: Matrix3x4, child: Matrix3x4) -> Matrix3x4:
    return (
        (
            parent[0][0] * child[0][0] + parent[0][1] * child[1][0] + parent[0][2] * child[2][0],
            parent[0][0] * child[0][1] + parent[0][1] * child[1][1] + parent[0][2] * child[2][1],
            parent[0][0] * child[0][2] + parent[0][1] * child[1][2] + parent[0][2] * child[2][2],
            parent[0][0] * child[0][3]
            + parent[0][1] * child[1][3]
            + parent[0][2] * child[2][3]
            + parent[0][3],
        ),
        (
            parent[1][0] * child[0][0] + parent[1][1] * child[1][0] + parent[1][2] * child[2][0],
            parent[1][0] * child[0][1] + parent[1][1] * child[1][1] + parent[1][2] * child[2][1],
            parent[1][0] * child[0][2] + parent[1][1] * child[1][2] + parent[1][2] * child[2][2],
            parent[1][0] * child[0][3]
            + parent[1][1] * child[1][3]
            + parent[1][2] * child[2][3]
            + parent[1][3],
        ),
        (
            parent[2][0] * child[0][0] + parent[2][1] * child[1][0] + parent[2][2] * child[2][0],
            parent[2][0] * child[0][1] + parent[2][1] * child[1][1] + parent[2][2] * child[2][1],
            parent[2][0] * child[0][2] + parent[2][1] * child[1][2] + parent[2][2] * child[2][2],
            parent[2][0] * child[0][3]
            + parent[2][1] * child[1][3]
            + parent[2][2] * child[2][3]
            + parent[2][3],
        ),
    )


def _apply_transform(transform: Matrix3x4, vertex: Vec3) -> Vec3:
    x, y, z = vertex
    return (
        transform[0][0] * x + transform[0][1] * y + transform[0][2] * z + transform[0][3],
        transform[1][0] * x + transform[1][1] * y + transform[1][2] * z + transform[1][3],
        transform[2][0] * x + transform[2][1] * y + transform[2][2] * z + transform[2][3],
    )


def _scale_vertex(vertex: Vec3, scale: float) -> Vec3:
    return vertex[0] * scale, vertex[1] * scale, vertex[2] * scale


def _face_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    normal = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
    if length == 0.0:
        return 0.0, 0.0, 1.0
    return normal[0] / length, normal[1] / length, normal[2] / length


def _first_child(element: ElementTree.Element, name: str) -> ElementTree.Element | None:
    return next(_children(element, name), None)


def _children(element: ElementTree.Element, name: str) -> Iterable[ElementTree.Element]:
    return (child for child in element if _local_name(child.tag) == name)


def _iter_descendants(element: ElementTree.Element, name: str) -> Iterable[ElementTree.Element]:
    return (child for child in element.iter() if _local_name(child.tag) == name)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_size(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", 1)
        width = int(width_text)
        height = int(height_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("size must use WIDTHxHEIGHT, for example 1000x720") from error

    if width < 320 or height < 240:
        raise argparse.ArgumentTypeError("size must be at least 320x240")
    return width, height


def _print_summary(mesh: Mesh) -> None:
    mins, maxs = mesh.bounds
    print(f"Loaded: {mesh.source}")
    print(f"Model part: {mesh.model_part}")
    print(f"Unit: {mesh.unit} (display geometry converted to millimeters)")
    print(f"Vertices: {len(mesh.vertices):,}")
    print(f"Triangles: {len(mesh.triangles):,}")
    print(
        "Bounds mm: "
        f"x {mins[0]:.3f}..{maxs[0]:.3f}, "
        f"y {mins[1]:.3f}..{maxs[1]:.3f}, "
        f"z {mins[2]:.3f}..{maxs[2]:.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read and display a rotating .3mf model.")
    parser.add_argument("model", type=Path, help="Path to a .3mf file")
    parser.add_argument("--size", type=_parse_size, default=(1000, 720), help="Window size, e.g. 1000x720")
    parser.add_argument("--speed", type=float, default=35.0, help="Automatic rotation speed in degrees/second")
    parser.add_argument("--wireframe", action="store_true", help="Render triangles as wireframe")
    parser.add_argument("--no-cull", action="store_true", help="Disable back-face culling")
    parser.add_argument("--axes", action="store_true", help="Show RGB XYZ axes at the model minimum corner")
    parser.add_argument("--info", action="store_true", help="Only read the file and print mesh information")
    args = parser.parse_args(argv)

    try:
        mesh = load_3mf(args.model)
    except (OSError, zipfile.BadZipFile, ElementTree.ParseError, ValueError) as error:
        print(f"Could not load {args.model}: {error}", file=sys.stderr)
        return 1

    _print_summary(mesh)
    if args.info:
        return 0

    width, height = args.size
    run_viewer(
        mesh,
        width=width,
        height=height,
        rotation_speed=args.speed,
        wireframe=args.wireframe,
        cull_faces=not args.no_cull,
        show_axes=args.axes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
