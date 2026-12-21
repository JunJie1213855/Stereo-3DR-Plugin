#!/usr/bin/env python3
"""Render/check orientation overlay while orbiting, panning, zooming, resetting."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from TexturedMeshViewer import OrientationInset, np, o3d


def run(width, height, output):
    vis = o3d.visualization.Visualizer()
    assert vis.create_window(width=width, height=height, visible=False)
    try:
        options = vis.get_render_option()
        options.background_color = np.array([0.12, 0.12, 0.12])
        options.light_on = False
        options.mesh_show_back_face = True
        box = o3d.geometry.TriangleMesh.create_box()
        box.translate([-0.5, -0.5, -0.5])
        box.compute_vertex_normals()
        box.paint_uniform_color([0.6, 0.6, 0.6])
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.8)
        original = np.asarray(axes.vertices).copy()
        vis.add_geometry(box)
        vis.add_geometry(axes)
        inset = OrientationInset(vis)
        inset.fit_view()
        control = vis.get_view_control()
        initial = control.convert_to_pinhole_camera_parameters().extrinsic.copy()

        def render(path):
            for _ in range(4):
                vis.poll_events()
                inset.update()
                vis.update_renderer()
                time.sleep(0.02)
            image = np.asarray(vis.capture_screen_float_buffer(do_render=True)).copy()
            o3d.io.write_image(str(path), o3d.geometry.Image(
                np.clip(image * 255, 0, 255).astype(np.uint8)))
            # Fixed screen-space bounds, independent of view transform.
            # Sample inside/outside the border to avoid filtered edge pixels.
            expected = np.array([30, 34, 40]) / 255
            for row, column in [(150, 20), (150, 231), (255, 30)]:
                np.testing.assert_allclose(image[row, column], expected, atol=2/255)
            for row, column in [(150, 14), (150, 238), (262, 30)]:
                np.testing.assert_allclose(image[row, column], [0.12]*3, atol=2/255)
            return image[16:260, 16:236]

        before = render(output / f"axes_{width}_initial.png")
        control.rotate(230, 125)
        control.translate(50, 40)
        control.scale(1.2)
        after = render(output / f"axes_{width}_rotated.png")
        assert np.mean(np.abs(before - after)) > 0.005, "Triad did not rotate"
        np.testing.assert_array_equal(np.asarray(axes.vertices), original)
        # Repeated fits must not include the near-camera overlay in map bounds.
        for _ in range(3):
            inset.fit_view()
            np.testing.assert_allclose(
                control.convert_to_pinhole_camera_parameters().extrinsic,
                initial, atol=1e-9)
        restored = render(output / f"axes_{width}_reset.png")
        np.testing.assert_allclose(restored, before, atol=2/255)
    finally:
        vis.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for dimensions in [(1280, 800), (960, 640)]:
        run(*dimensions, args.output)
    print("Axes render checks passed: rotate/pan/zoom/reset; two window sizes")
