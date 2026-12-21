"""Exercise archive and folder selection without distributing any P4 materials."""
from pathlib import Path
import hashlib
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import start_web as launch


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "P4 package.zip"
        self.data = {k:k.encode() for k in launch.FILES}
        manifest = {k:hashlib.sha256(v).hexdigest() for k,v in self.data.items()}
        fake = patch.multiple(launch, CACHE=self.root/"workspace", MANIFEST=manifest)
        fake.start()
        self.addCleanup(fake.stop)

    def test_only_trusted_names(self):
        with ZipFile(self.source, "w") as z:
            for k,v in self.data.items():
                z.writestr("class/P4/"+k,v)
            z.writestr("class/P4/test.py","original code")
        path=launch.import_course(self.source)
        self.assertEqual(launch.import_course(path/"openclip.npz"),path)
        self.assertFalse((path/"test.py").exists())
        self.assertEqual(len(list((path/"demo_data/images").glob("*.jpg"))),10)

    def test_incomplete_package(self):
        with ZipFile(self.source, "w") as z:
            z.writestr("openclip.npz",b"wrong")
        with self.assertRaises(ValueError):
            launch.import_course(self.source)

    def test_reject_changed_weight(self):
        with ZipFile(self.source, "w") as z:
            for k,v in self.data.items():
                z.writestr(k,v if k!="openclip.npz" else b"bad")
        with self.assertRaises(ValueError):
            launch.import_course(self.source)
