"""Offline GGUF layout, launcher and failure-path tests. No CUDA required."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json
import os
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_dense_cache as pack
import wizza_router as router
import wizza_launcher as launcher


def text(v):
    b = v.encode()
    return struct.pack("<Q", len(b)) + b


def fixture(p, rows, align=64, number=0, count=1, total=None, version=3, experts=0):
    kv = {"general.architecture": "muse-glimmer", "general.alignment": align,
          "muse-glimmer.block_count": 4, "muse-glimmer.expert_count": experts}
    if count > 1:
        kv.update({"split.no": number, "split.count": count, "split.tensors.count": total})
    header = struct.pack("<4sIQQ", b"GGUF", version, len(rows), len(kv))
    for k, v in kv.items():
        header += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    data = b""
    for name, kind, elements, raw in rows:
        header += text(name) + struct.pack("<IQIQ", 1, elements, kind, len(data))
        data += raw + bytes((-len(raw)) % align)
    p.write_bytes(header + bytes((-len(header)) % align) + data)


def read(p):
    d = {}
    kv, _, rows = tune._scan_shard_tensors(p, read_kv=True, directory=d)
    b = p.read_bytes()
    return kv, {name: (kind, b[d["data"] + d["records"][name][2]:][:size]) for name, kind, size in rows}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache/dense"
        self.folder = self.root / "models"
        self.folder.mkdir()
        self.path = self.folder / "Muse-Glimmer-Q4_K_M.gguf"
        self.rows = [("output.weight", 14, 256, b"a"*210), ("blk.3.ffn_up.weight", 13, 256, b"b"*176),
                     ("blk.0.attn_q.weight", 12, 256, b"c"*144), ("token_embd.weight", 30, 32, b"d"*64)]
        fixture(self.path, self.rows)
        self.cfg = dict(engine_kind="llamacpp", args=["-m", str(self.path), "-ctk", "bf16"])
        self.report = SimpleNamespace(warnings=[], changes=[], hardware=tune.HardwareProfile())
        env = patch.dict(os.environ, WIZZA_DENSE_CACHE=str(self.cache), WIZZA_DENSE_AUTOPACK="1",
                         WIZZA_DENSE_PACK="1", WIZZA_DENSE_VERIFY="0")
        env.start()
        self.addCleanup(env.stop)

    def prepare(self):
        return pack.prepare_dense(self.cfg, self.root, self.report, lambda _: None)

    def build(self, p=None):
        return pack.ensure_pack(p or self.path, self.cache, lambda _: None)

    def test_mixed_native_layout(self):
        for v in (2, 3):
            fixture(self.path, self.rows, version=v, align=128)
            original = self.path.read_bytes()
            new, status = self.build()
            self.assertEqual(status, "built")
            self.assertEqual(original, self.path.read_bytes())
            self.assertEqual(read(new), read(self.path))
            self.assertEqual(list(read(new)[1]), [r[0] for r in reversed(self.rows)])
            self.assertEqual(self.build(), (new, "hit"))
            self.assertEqual(self.prepare()["args"], ["-m", str(new), "-ctk", "bf16"])

    def test_shard_invalidation(self):
        a, b = (self.folder / f"test-{i:05d}-of-00002.gguf" for i in (1, 2))
        fixture(a, self.rows[:2], number=0, count=2, total=4)
        with self.assertRaises(OSError):
            self.build(a)
        fixture(b, self.rows[2:], number=1, count=2, total=4)
        old = tune.inspect_gguf_spec(a)
        out, _ = self.build(a)
        self.assertEqual(read(out.parent/b.name), read(b))
        fixture(b, self.rows[2:], align=256, number=1, count=2, total=4)
        self.assertIsNot(old, tune.inspect_gguf_spec(a))
        self.assertNotEqual(out, self.build(a)[0])
        fixture(b, self.rows[2:], number=0, count=2, total=4)
        with self.assertRaises(ValueError):
            self.build(a)

    def test_unknown_type_kept_opaque(self):
        fixture(self.path, self.rows + [("blk.2.new.weight", 999, 1, b"opaque")])
        self.assertEqual(read(self.path), read(self.build()[0]))

    def test_original_on_failure(self):
        with patch.object(pack.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            self.assertIs(self.cfg, self.prepare())
        with patch.object(pack, "_verify", side_effect=ValueError("readback mismatch")):
            self.assertIs(self.cfg, self.prepare())
        self.assertFalse(list(self.cache.iterdir()))
        new, _ = self.build()
        new.write_bytes(b"broken")
        self.assertIs(self.cfg, self.prepare())
        self.assertTrue(self.report.warnings)

    def test_strict_integrity(self):
        new, _ = self.build()
        s = new.stat()
        with new.open("r+b") as f:
            f.seek(-64, 2)
            f.write(b"x")
        os.utime(new, ns=(s.st_atime_ns, s.st_mtime_ns))
        with patch.dict(os.environ, WIZZA_DENSE_VERIFY="1"):
            self.assertIs(self.cfg, self.prepare())

    def test_exclusions(self):
        with patch.dict(os.environ, WIZZA_DENSE_AUTOPACK="0"):
            self.assertIs(self.cfg, self.prepare())
        self.cfg["env"] = {"WIZZA_DENSE_PACK": "1"}
        self.assertIs(self.cfg, self.prepare())
        self.cfg["env"] = {}
        # Same-size rewrites can keep the original mtime and reuse the cached dense spec.
        moe = self.folder / "Muse-Glimmer-MoE-Q4_K_M.gguf"
        fixture(moe, self.rows, experts=64)
        self.cfg["args"][1] = str(moe)
        self.assertTrue(tune.inspect_gguf_spec(moe).is_moe)
        self.assertIs(self.cfg, self.prepare())
        self.assertFalse(self.cache.exists())

    def test_menu_and_siblings(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/wizza-gguf.exe").touch()
        (self.folder/"dflash-other.gguf").touch()
        other = self.folder/"Muse-Glimmer-Q6_K.gguf"
        fixture(other, self.rows)
        with patch.object(launcher, "WIZZA_ROOT", self.root):
            dm = launcher._file_model(self.path)
            self.assertIn("Dense v2 Auto", launcher._label(dm))
            self.assertIsNone(dm.dflash2_path)
            cfg = json.loads(launcher._prepare(dm, "focus").read_text(encoding="utf8"))
            self.assertTrue(cfg["dense_autopack"])
            self.assertNotIn("-md", cfg["args"])
            self.assertEqual((self.root/cfg["args"][1]).resolve(), self.path)
            self.assertNotEqual(self.build()[0], self.build(other)[0])


if __name__ == "__main__":
    unittest.main()
