import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location(
    "bridge", Path(__file__).resolve().parent.parent / "runtime" / "bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def command(backend, args=""):
    with mock.patch.dict(os.environ, {"POM_COMFYUI_ARGS": args}):
        return bridge.comfy_command(Path("/rt") / backend / "source", Path("/home"), 1234)


class ComfyCommand(unittest.TestCase):
    def test_rocm_disables_dynamic_vram(self):
        self.assertIn("--disable-dynamic-vram", command("rocm7.2"))

    def test_other_backends_keep_dynamic_vram(self):
        for backend in ("cu130", "cu128", "cpu"):
            self.assertNotIn("--disable-dynamic-vram", command(backend))

    def test_explicit_flag_wins_on_rocm(self):
        cmd = command("rocm7.2", "--enable-dynamic-vram\n--lowvram")
        self.assertNotIn("--disable-dynamic-vram", cmd)
        self.assertEqual(cmd[-2:], ["--enable-dynamic-vram", "--lowvram"])
        self.assertEqual(command("rocm7.2", "--disable-dynamic-vram").count("--disable-dynamic-vram"), 1)


if __name__ == "__main__":
    unittest.main()
