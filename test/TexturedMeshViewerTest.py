#!/usr/bin/env python3
"""Open3D image-channel regression checks; run in the viewer environment."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from TexturedMeshViewer import load_scene, view_rpy_degrees, np, o3d


class TextureImageTest(unittest.TestCase):
    def check_image(self, pixels, expected):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertTrue(o3d.io.write_image(
                str(root / "photo.png"), o3d.geometry.Image(pixels)))
            (root / "model.mtl").write_text(
                "newmtl photo\nKd 1 1 1\nmap_Kd photo.png\n")
            (root / "model.obj").write_text(
                "mtllib model.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
                "vt 0 0\nvt 1 0\nvt 0 1\nusemtl photo\nf 1/1 2/2 3/3\n")
            manifest = root / "scene.json"
            manifest.write_text(json.dumps({
                "version": 1, "obj": "model.obj",
                "triangles": 1, "textured_triangles": 1}))
            meshes, stats = load_scene(manifest)
            self.assertEqual(stats["textured_triangles"], 1)
            self.assertEqual(len(meshes), 1)
            # OBJ import flips PNG rows for the OpenGL bottom-left origin.
            np.testing.assert_array_equal(
                np.asarray(meshes[0].textures[0]), np.flipud(expected))
            # Display conversion must leave exported photos unchanged.
            np.testing.assert_array_equal(
                np.asarray(o3d.io.read_image(str(root / "photo.png"))), pixels)

    def test_grayscale_is_displayed_as_rgb(self):
        gray = np.arange(16, dtype=np.uint8).reshape(4, 4) * 16
        self.check_image(gray, np.repeat(gray[:, :, None], 3, axis=2))

    def test_rgb_channels_are_preserved(self):
        rgb = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5
        self.check_image(rgb, rgb)


class ViewAngleTest(unittest.TestCase):
    def test_world_identity_and_quarter_turn(self):
        np.testing.assert_allclose(view_rpy_degrees(np.eye(4)), [0, 0, 0])
        camera = np.eye(4)
        camera[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        np.testing.assert_allclose(view_rpy_degrees(camera), [0, 0, 90])
        camera[:3, 3] = [123, -40, 0.5]
        np.testing.assert_allclose(view_rpy_degrees(camera), [0, 0, 90])

    def test_pitch_singularity_remains_finite(self):
        camera = np.eye(4)
        camera[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        np.testing.assert_allclose(view_rpy_degrees(camera), [0, 90, 0])


if __name__ == "__main__":
    unittest.main()
