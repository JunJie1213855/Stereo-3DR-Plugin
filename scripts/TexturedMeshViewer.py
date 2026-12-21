#!/usr/bin/env python3
"""Independent Open3D ROS viewer for immutable OBJ/MTL/PNG scene bundles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import site
import sys
import threading
import time
import numpy as np
# Load system NumPy first; optionally discover a local Open3D installation.
try:
    import open3d as o3d
except ModuleNotFoundError as error:
    if error.name != "open3d":
        raise
    sys.path.append(site.getusersitepackages())
    import open3d as o3d


def load_scene(manifest_path):
    manifest_path = Path(manifest_path).expanduser().resolve()
    if manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError("Texture manifest is unexpectedly large")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported textured scene version")
    obj = (manifest_path.parent / manifest["obj"]).resolve()
    if obj.parent != manifest_path.parent or obj.suffix != ".obj":
        raise ValueError("Expected an OBJ in the scene directory")
    source = o3d.io.read_triangle_mesh(str(obj), enable_post_processing=False)
    triangles = np.asarray(source.triangles)
    if not len(triangles) or not source.has_triangle_uvs():
        raise ValueError("Scene has no triangular geometry/UV coordinates")
    if len(triangles) != manifest["triangles"]:
        raise ValueError("Scene face count differs from completed manifest")
    uv = np.asarray(source.triangle_uvs).reshape(-1, 3, 2)
    if not np.isfinite(np.asarray(source.vertices)).all() or not np.isfinite(uv).all():
        raise ValueError("Non-finite scene geometry/UVs")
    source.compute_vertex_normals()
    ids = np.asarray(source.triangle_material_ids)
    if len(ids) != len(triangles):
        raise ValueError("OBJ material assignments missing")
    geometries = []
    textured = 0
    for material_id in np.unique(ids):
        selected = ids == material_id
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = source.vertices
        mesh.vertex_normals = source.vertex_normals
        mesh.triangles = o3d.utility.Vector3iVector(triangles[selected])
        image = (source.textures[int(material_id)]
                 if 0 <= material_id < len(source.textures) else None)
        pixels = np.asarray(image) if image is not None else None
        if pixels is not None and pixels.ndim in (2, 3) and pixels.size > 0:
            # Legacy OpenGL treats a single channel as red. Replicate mono
            # intensity for display; keep the exported source PNG unchanged.
            if pixels.ndim == 2 or pixels.shape[2] == 1:
                gray = pixels if pixels.ndim == 2 else pixels[:, :, 0]
                image = o3d.geometry.Image(
                    np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2)))
            mesh.triangle_uvs = o3d.utility.Vector2dVector(uv[selected].reshape(-1, 2))
            mesh.textures = [image]
            mesh.triangle_material_ids = o3d.utility.IntVector(
                np.zeros(np.count_nonzero(selected), dtype=np.int32))
            textured += int(np.count_nonzero(selected))
        else:
            mesh.paint_uniform_color([0.65, 0.65, 0.65])
        geometries.append(mesh)
    if textured != manifest["textured_triangles"]:
        raise ValueError(f"Textures missing: expected {manifest['textured_triangles']}, loaded {textured}")
    return geometries, {"triangles": len(triangles), "textured_triangles": textured,
                        "materials": len(geometries), "obj": str(obj)}


def view_rpy_degrees(world_from_view):
    """Return roll/pitch/yaw of the optical viewing camera in the world.

    Uses R = Rz(yaw) Ry(pitch) Rx(roll). At gimbal lock choose roll = 0.
    """
    rotation = np.asarray(world_from_view, dtype=float)[:3, :3]
    cosine_pitch = np.hypot(rotation[0, 0], rotation[1, 0])
    pitch = np.arctan2(-rotation[2, 0], cosine_pitch)
    if cosine_pitch > 1e-8:
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = np.arctan2(-rotation[0, 1], rotation[1, 1])
    return np.degrees([roll, pitch, yaw])


class OrientationInset:
    """Screen-anchored orientation panel for the legacy Open3D viewer.

    The quad is excluded from camera fitting. Its pixel bounds stay fixed as
    the main camera pans/zooms/rotates. Only orientation affects the triad.
    All OpenGL updates run on the viewer thread.
    """
    WIDTH, HEIGHT, MARGIN = 220, 244, 16
    DEPTH = 0.02

    def __init__(self, visualizer):
        self.vis = visualizer
        self.mesh = o3d.geometry.TriangleMesh()
        self.mesh.vertices = o3d.utility.Vector3dVector(np.zeros((4, 3)))
        self.mesh.triangles = o3d.utility.Vector3iVector([[0, 2, 1], [0, 3, 2]])
        self.mesh.triangle_uvs = o3d.utility.Vector2dVector(
            [[0, 1], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]])
        self.mesh.triangle_material_ids = o3d.utility.IntVector([0, 0])
        self.added = False
        self.previous_camera = None
        self.vis.get_view_control().set_constant_z_near(0.005)

    @staticmethod
    def panel_image(world_to_view):
        import cv2
        image = np.full((OrientationInset.HEIGHT, OrientationInset.WIDTH, 3),
                        [30, 34, 40], dtype=np.uint8)
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1),
                      (95, 103, 116), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(value, position, color=(225, 228, 235), size=0.46):
            cv2.putText(image, value, position, font, size, color, 1, cv2.LINE_AA)

        text("WORLD AXES / VIEW", (12, 22))
        origin = np.array([110, 105])
        colors = [(245, 75, 75), (75, 220, 105), (80, 150, 255)]
        rotation = world_to_view[:3, :3]
        # Farther arrows first, so the frontmost axis stays readable.
        for axis in np.argsort(rotation[2, :])[::-1]:
            direction = rotation[:2, axis]
            end = np.rint(origin + 54 * direction).astype(int)
            color = colors[axis]
            if np.linalg.norm(direction) < 0.08:
                cv2.circle(image, tuple(origin), 5, color,
                           -1 if rotation[2, axis] < 0 else 1, cv2.LINE_AA)
            else:
                cv2.arrowedLine(image, tuple(origin), tuple(end), color, 2,
                                cv2.LINE_AA, tipLength=0.16)
            label = np.rint(end + [5, -5]).astype(int)
            text("XYZ"[axis], tuple(label), color, 0.5)
        cv2.circle(image, tuple(origin), 3, (230, 230, 235), -1, cv2.LINE_AA)
        cv2.line(image, (12, 172), (208, 172), (70, 78, 90), 1)
        text("VIEW RPY [deg]", (12, 190), size=0.42)
        world_from_view = np.eye(4)
        world_from_view[:3, :3] = rotation.T
        roll, pitch, yaw = view_rpy_degrees(world_from_view)
        text(f"R {roll:+7.1f}   P {pitch:+7.1f}", (12, 211), size=0.41)
        text(f"Y {yaw:+7.1f}", (12, 232), size=0.41)
        return image

    def update(self):
        camera = self.vis.get_view_control().convert_to_pinhole_camera_parameters()
        intrinsic = camera.intrinsic
        extrinsic = camera.extrinsic
        matrix = intrinsic.intrinsic_matrix
        # A minimized/orthographic view may not expose a pinhole camera.
        if (intrinsic.width <= 0 or intrinsic.height <= 0
                or not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
            return
        signature = np.r_[extrinsic.ravel(), matrix.ravel(),
                          intrinsic.width, intrinsic.height]
        if (self.previous_camera is not None
                and np.allclose(signature, self.previous_camera, rtol=0, atol=1e-10)):
            return
        self.previous_camera = signature
        # Fit even a resized small window without leaving its client area.
        margin = min(self.MARGIN, intrinsic.width / 8, intrinsic.height / 8)
        scale = min(1.0, (intrinsic.width - 2 * margin) / self.WIDTH,
                    (intrinsic.height - 2 * margin) / self.HEIGHT)
        pixels = np.array([[margin, margin],
                           [margin + self.WIDTH * scale, margin],
                           [margin + self.WIDTH * scale, margin + self.HEIGHT * scale],
                           [margin, margin + self.HEIGHT * scale]])
        rays = np.column_stack((pixels, np.ones(4))) @ np.linalg.inv(matrix).T
        view_points = rays * self.DEPTH
        # E maps world to optical camera coordinates (x right, y down, z forward).
        world_points = (view_points - extrinsic[:3, 3]) @ extrinsic[:3, :3]
        self.mesh.vertices = o3d.utility.Vector3dVector(world_points)
        self.mesh.compute_vertex_normals()
        image = self.panel_image(extrinsic)
        # Direct OpenGL texture upload needs bottom-first image rows.
        self.mesh.textures = [o3d.geometry.Image(np.ascontiguousarray(np.flipud(image)))]
        if self.added:
            self.vis.update_geometry(self.mesh)
        else:
            self.vis.add_geometry(self.mesh, reset_bounding_box=False)
            self.added = True

    def fit_view(self):
        # A screen overlay must never become part of the map's bounding box.
        if self.added:
            self.vis.remove_geometry(self.mesh, reset_bounding_box=False)
            self.added = False
        self.vis.reset_view_point(True)
        self.previous_camera = None
        self.update()
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--headless", action="store_true",
                        help="Invisible window for checks; requires GL/display")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--exit-after-updates", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=0)
    parser.add_argument("--topic", default="/stereo/textured_mesh")
    parser.add_argument("--world-axis-size", type=float, default=0.5,
                        help="World-origin axis length in metres (default: 0.5)")
    import rclpy
    from rclpy.utilities import remove_ros_args
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String
    args = parser.parse_args(remove_ros_args()[1:])
    if not np.isfinite(args.world_axis_size) or args.world_axis_size <= 0:
        parser.error("--world-axis-size must be finite and positive")
    if args.validate_only:
        if args.manifest is None:
            parser.error("--validate-only requires --manifest")
        _, stats = load_scene(args.manifest)
        print(json.dumps(stats), flush=True)
        return
    rclpy.init()
    node = rclpy.create_node("stereo_textured_mesh_viewer")
    topic = node.declare_parameter("topic", args.topic).value
    axis_size = node.declare_parameter("world_axis_size", args.world_axis_size).value
    if not np.isfinite(axis_size) or axis_size <= 0:
        node.destroy_node()
        rclpy.shutdown()
        raise ValueError("world_axis_size must be finite and positive")
    lock = threading.Lock()
    latest = [str(args.manifest) if args.manifest else None, 0]

    def receive(message):
        with lock:
            latest[:] = [message.data, latest[1] + 1]

    subscription = node.create_subscription(
        String, topic, receive,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL))
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()
    loader = ThreadPoolExecutor(max_workers=1)
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(window_name="stereo_recon textured TSDF",
                             width=1280, height=800, visible=not args.headless):
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        loader.shutdown(wait=False, cancel_futures=True)
        raise RuntimeError("Cannot create Open3D window; check WSLg DISPLAY/OpenGL")
    options = vis.get_render_option()
    options.background_color = np.array([0.12, 0.12, 0.12])
    options.light_on = False
    options.mesh_show_back_face = True
    # This frame stays at world (0, 0, 0), independent of mesh updates/reset.
    world_axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=float(axis_size), origin=[0, 0, 0])
    vis.add_geometry(world_axes)
    inset = OrientationInset(vis)
    vis.register_key_callback(ord("R"), lambda _: inset.fit_view())
    geometries = []
    future = None
    loading_token = None
    applied_token = -1
    updates = 0
    started = time.monotonic()
    try:
        while rclpy.ok() and vis.poll_events():
            with lock:
                path, token = latest
            if token != applied_token and not path:
                for geometry in geometries:
                    vis.remove_geometry(geometry, reset_bounding_box=False)
                geometries = []
                applied_token = token
            if future is not None and future.done():
                try:
                    loaded, stats = future.result()
                    with lock:
                        current_token = latest[1]
                    if loading_token == current_token:
                        camera = (vis.get_view_control().convert_to_pinhole_camera_parameters()
                                  if geometries else None)
                        for geometry in geometries:
                            vis.remove_geometry(geometry, reset_bounding_box=False)
                        first = not geometries
                        geometries = loaded
                        for geometry in geometries:
                            vis.add_geometry(geometry, reset_bounding_box=first)
                        if camera is not None:
                            vis.get_view_control().convert_from_pinhole_camera_parameters(
                                camera, allow_arbitrary=True)
                        else:
                            inset.fit_view()
                        applied_token = loading_token
                        updates += 1
                        node.get_logger().info(json.dumps(stats))
                except Exception as error:
                    node.get_logger().warning(f"Texture scene load failed: {error}")
                    applied_token = loading_token
                future = None
            if future is None and path and token != applied_token:
                future = loader.submit(load_scene, path)
                loading_token = token
            inset.update()
            vis.update_renderer()
            if args.exit_after_updates and updates >= args.exit_after_updates:
                for _ in range(5):
                    vis.poll_events()
                    inset.update()
                    vis.update_renderer()
                    time.sleep(0.02)
                if args.screenshot:
                    args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                    vis.capture_screen_image(str(args.screenshot), do_render=True)
                break
            if args.timeout and time.monotonic() - started > args.timeout:
                raise TimeoutError("No textured update before viewer timeout")
            time.sleep(0.02)
    finally:
        vis.destroy_window()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        ros_thread.join(timeout=2)
        loader.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
