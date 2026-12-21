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

    def test_nested_archive_and_renamed_checkpoint(self):
        import io
        inner=io.BytesIO()
        with ZipFile(inner,"w") as z:
            for k,v in self.data.items():
                z.writestr("P4/"+k.replace("openclip.npz","openclip (1).npz"),v)
        with ZipFile(self.source,"w") as z:
            z.writestr("课程/P4.zip",inner.getvalue())
        self.assertTrue(launch.valid(launch.import_course(self.source)))

    def test_tool_archive_message(self):
        with ZipFile(self.source,"w") as z:
            z.writestr("tool/Start.cmd",b"")
        with self.assertRaisesRegex(ValueError,"启动工具包"):
            launch.import_course(self.source)

    def test_separate_gallery_and_weights(self):
        with ZipFile(self.source,"w") as z:
            for k,v in self.data.items():
                if k!="openclip.npz":
                    z.writestr(k,v)
        with self.assertRaisesRegex(ValueError,"openclip.npz"):
            launch.import_course(self.source)
        weight=self.root/"openclip (2).npz"
        weight.write_bytes(self.data["openclip.npz"])
        self.assertTrue(launch.valid(launch.import_course(weight)))

    def test_unpacked_directory(self):
        for k,v in self.data.items():
            p=self.root/"P4"/k
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_bytes(v)
        self.assertEqual(launch.import_course(self.root/"P4/openclip.npz"),self.root/"P4")
