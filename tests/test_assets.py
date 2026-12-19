"""Exercise the offline installer against a local directory of files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from setup_assets import FILES, install


def stage(root: Path, name: str, nested: bool) -> Path:
    source = root / "source"
    target = source / name if nested else source
    target.mkdir(parents=True, exist_ok=True)
    for file in FILES[name]:
        (target / file).write_text(file)
    return source


class InstallTest(unittest.TestCase):
    def test_install_inference_once(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = stage(root, "inference", nested=True)

            install("inference", root / "assets", source)
            for file in FILES["inference"]:
                (source / "inference" / file).unlink()
            install("inference", root / "assets", source)

            target = root / "assets/inference"
            for file in FILES["inference"]:
                self.assertEqual((target / file).read_text(), file)
            self.assertFalse((root / "assets/cv").exists())

    def test_install_cv(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            install("cv", root / "assets", stage(root, "cv", nested=True))
            target = root / "assets/cv"
            self.assertTrue((target / "folds.csv").is_file())
            self.assertEqual(len(list(target.glob("*.safetensors"))), 5)

    def test_install_from_flat_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            install("inference", root / "assets", stage(root, "inference", nested=False))
            target = root / "assets/inference"
            for file in FILES["inference"]:
                self.assertEqual((target / file).read_text(), file)

    def test_no_partial_files_left(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            install("inference", root / "assets", stage(root, "inference", nested=True))
            self.assertEqual(list((root / "assets/inference").glob("*.part")), [])
