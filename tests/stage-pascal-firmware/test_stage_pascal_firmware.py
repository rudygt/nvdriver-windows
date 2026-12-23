#!/usr/bin/env python3
"""Unit tests for tools/stage_pascal_firmware.py: default paths, DriverStore discovery and
firmware selection.

The mock and synthetic-image tests need no NVIDIA files: selection runs against a small
hand-built PE image whose test-only roles and hashes are made up here. Set NV_WIN_PASCAL_SYS to an R580
nvlddmkm.sys (582.78) to also run the discovery path end to end against the
real driver; that test is skipped otherwise and stages only into a temp dir.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import stage_pascal_firmware as stage  # noqa: E402

PACKAGE_A = "nv_dispi.inf_amd64_0a1b2c3d4e5f6a7b"
PACKAGE_B = "nv_dispi.inf_amd64_f0e1d2c3b4a59687"  # sorts after PACKAGE_A


def make_windows_tree(root: Path, packages: List[str]) -> Dict[str, Path]:
    """A fake %SystemRoot% with DriverStore packages that each hold an nvlddmkm.sys."""
    repo = root / "System32" / "DriverStore" / "FileRepository"
    paths = {}
    for name in packages:
        (repo / name).mkdir(parents=True)
        sys_path = repo / name / "nvlddmkm.sys"
        sys_path.write_bytes(name.encode())
        paths[name] = sys_path
    return paths


def fake_loader(missing_by_package: Dict[str, List[str]]):
    """load_source stand-in: the package name decides which roles are missing."""
    calls: List[Path] = []

    def load(path: Path, roles: object = None) -> stage.Source:
        calls.append(path)
        return stage.Source(path, path.read_bytes(), [], list(missing_by_package[path.parent.name]))

    return load, calls


def truncated_pe() -> bytes:
    """88 bytes: MZ, e_lfanew = 0x40, PE signature, and no optional header."""
    data = bytearray(88)
    data[:2] = b"MZ"
    data[0x3C:0x40] = (0x40).to_bytes(4, "little")
    data[0x40:0x44] = b"PE\0\0"
    return bytes(data)


def run_main(argv: List[str]) -> int:
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return stage.main(argv)


class SystemRootDefaults(unittest.TestCase):
    def test_default_out_follows_systemroot(self) -> None:
        with mock.patch.dict(os.environ, {"SystemRoot": r"D:\Windows"}, clear=True):
            self.assertEqual(
                stage.default_out(),
                Path(os.path.join(r"D:\Windows", "System32", "drivers", "pascal_gp10x.bin")),
            )

    def test_driver_store_glob_follows_systemroot(self) -> None:
        with mock.patch.dict(os.environ, {"SystemRoot": r"D:\Windows"}, clear=True):
            self.assertEqual(
                stage.driver_store_glob(),
                os.path.join(r"D:\Windows", "System32", "DriverStore", "FileRepository", "nv_dispi.inf_amd64_*"),
            )

    def test_windir_is_used_when_systemroot_is_absent(self) -> None:
        with mock.patch.dict(os.environ, {"windir": r"E:\WIN"}, clear=True):
            self.assertTrue(str(stage.default_out()).startswith(r"E:\WIN"))

    def test_no_systemroot_fails_with_a_hint(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                stage.default_out()
        self.assertIn("--out", str(ctx.exception.code))

    def test_no_hardcoded_c_windows(self) -> None:
        source = (ROOT / "tools" / "stage_pascal_firmware.py").read_text(encoding="utf-8")
        self.assertNotIn("C:\\Windows", source)

    def test_sys_alone_writes_under_systemroot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Windows"
            sys_path = Path(tmp) / "nvlddmkm.sys"
            sys_path.write_bytes(b"x")
            load, _ = fake_loader({Path(tmp).name: []})
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "load_source", load
            ):
                self.assertEqual(run_main(["--sys", str(sys_path)]), 0)
            self.assertTrue((root / "System32" / "drivers" / "pascal_gp10x.bin").is_file())

    def test_explicit_out_overrides_systemroot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Windows"
            sys_path = Path(tmp) / "nvlddmkm.sys"
            sys_path.write_bytes(b"x")
            out = Path(tmp) / "elsewhere" / "fw.bin"
            load, _ = fake_loader({Path(tmp).name: []})
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "load_source", load
            ):
                self.assertEqual(run_main(["--sys", str(sys_path), "--out", str(out)]), 0)
            self.assertTrue(out.is_file())
            self.assertFalse((root / "System32").exists())

    def test_dry_run_needs_no_systemroot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sys_path = Path(tmp) / "nvlddmkm.sys"
            sys_path.write_bytes(b"x")
            load, _ = fake_loader({Path(tmp).name: []})
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(stage, "load_source", load):
                self.assertEqual(run_main(["--sys", str(sys_path), "--dry-run"]), 0)


class DriverStoreDiscovery(unittest.TestCase):
    def discover(self, missing: Dict[str, List[str]]):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_windows_tree(root, list(missing))
            load, calls = fake_loader(missing)
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "load_source", load
            ), redirect_stderr(io.StringIO()):
                source = stage.locate_sys(None, None)
            return source, paths, calls

    def test_searches_the_systemroot_driver_store(self) -> None:
        source, paths, _ = self.discover({PACKAGE_A: []})
        self.assertEqual(source.path, paths[PACKAGE_A])

    def test_newest_sorted_complete_package_wins(self) -> None:
        source, paths, calls = self.discover({PACKAGE_A: [], PACKAGE_B: []})
        self.assertEqual(source.path, paths[PACKAGE_B])
        self.assertEqual(calls, [paths[PACKAGE_B]])  # the older one is not even read

    def test_incomplete_newest_package_is_passed_over(self) -> None:
        source, paths, _ = self.discover({PACKAGE_A: [], PACKAGE_B: ["acr_load_image"]})
        self.assertEqual(source.path, paths[PACKAGE_A])
        self.assertEqual(source.missing, [])

    def test_no_complete_package_reports_the_newest(self) -> None:
        source, paths, _ = self.discover({PACKAGE_A: ["a", "b"], PACKAGE_B: ["c"]})
        self.assertEqual(source.path, paths[PACKAGE_B])
        self.assertEqual(source.missing, ["c"])

    def test_unreadable_package_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_windows_tree(root, [PACKAGE_A, PACKAGE_B])
            paths[PACKAGE_B].write_bytes(b"not a PE image")

            def pe_image(data: bytes) -> object:
                if data.startswith(b"not"):
                    raise ValueError("not a PE image (no MZ header)")
                return object()

            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "PeImage", pe_image
            ), mock.patch.object(stage, "select", lambda pe, roles: ([], [])), redirect_stderr(io.StringIO()):
                source = stage.locate_sys(None, None)
            self.assertEqual(source.path, paths[PACKAGE_A])

    def test_truncated_or_unreadable_packages_are_skipped(self) -> None:
        # Real PeImage: an 88-byte MZ/PE image (e_lfanew 0x40) passes the first header
        # checks and ends inside the optional header. Plus a newer package that cannot be
        # read. Discovery must pass over both and use the older complete package.
        package_c = "nv_dispi.inf_amd64_ff00000000000000"  # sorts last
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_windows_tree(root, [PACKAGE_A, PACKAGE_B, package_c])
            paths[PACKAGE_B].write_bytes(truncated_pe())
            real_read = Path.read_bytes
            real_pe = stage.PeImage

            def read_bytes(path: Path) -> bytes:
                if path == paths[package_c]:
                    raise PermissionError(13, "Permission denied")
                return real_read(path)

            def pe_image(data: bytes) -> object:
                return real_pe(data) if data.startswith(b"MZ") else object()

            err = io.StringIO()
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                Path, "read_bytes", read_bytes
            ), mock.patch.object(stage, "PeImage", pe_image), mock.patch.object(
                stage, "select", lambda pe, roles: ([], [])
            ), redirect_stderr(err):
                source = stage.locate_sys(None, None)
            self.assertEqual(source.path, paths[PACKAGE_A])
            self.assertIn("cannot read", err.getvalue())
            self.assertIn("truncated headers", err.getvalue())

    def test_explicit_truncated_or_unreadable_sys_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sys_path = Path(tmp) / "nvlddmkm.sys"
            sys_path.write_bytes(truncated_pe())
            out = Path(tmp) / "out.bin"
            with self.assertRaises(SystemExit) as ctx:
                run_main(["--sys", str(sys_path), "--out", str(out)])
            self.assertIn("truncated headers", str(ctx.exception.code))
            with mock.patch.object(Path, "read_bytes", side_effect=PermissionError(13, "Permission denied")):
                with self.assertRaises(SystemExit) as ctx:
                    run_main(["--sys", str(sys_path), "--out", str(out)])
            self.assertIn("cannot read", str(ctx.exception.code))
            self.assertFalse(out.exists())

    def test_no_package_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"SystemRoot": tmp}, clear=True):
                with self.assertRaises(SystemExit) as ctx:
                    stage.locate_sys(None, None)
        self.assertIn("nv_dispi.inf_amd64_*", str(ctx.exception.code))

    def test_explicit_driver_store_is_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_windows_tree(root, [PACKAGE_A, PACKAGE_B])
            load, calls = fake_loader({PACKAGE_A: ["acr_load_image"], PACKAGE_B: []})
            out = root / "out.bin"
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "load_source", load
            ):
                rc = run_main(["--driver-store", str(paths[PACKAGE_A].parent), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertEqual(calls, [paths[PACKAGE_A]])
            self.assertFalse(out.exists())

    def test_explicit_sys_is_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_windows_tree(root, [PACKAGE_A, PACKAGE_B])
            load, calls = fake_loader({PACKAGE_A: ["acr_load_image"], PACKAGE_B: []})
            out = root / "out.bin"
            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}, clear=True), mock.patch.object(
                stage, "load_source", load
            ):
                rc = run_main(["--sys", str(paths[PACKAGE_A]), "--out", str(out)])
            self.assertEqual(rc, 1)
            self.assertEqual(calls, [paths[PACKAGE_A]])
            self.assertFalse(out.exists())


BASE = 0x1_4000_0000
SEC_RVA = 0x1000
SEC_RAW = 0x400


def synthetic_pe(blobs: Dict[str, bytes], groups: List[List[tuple]], loose: List[str]) -> bytes:
    """A minimal PE32+ with one data section holding made-up firmware-shaped records.

    Every blob is stored uncompressed and gets a storage record {decoded, stored, data VA,
    flags}. Each entry of `groups` is a list of (tag, blob name) written as an archive group
    {count, 0, count x {tag, 0, storage VA}}. `loose` blobs get a storage record only.
    """
    sec = bytearray()

    def align() -> None:
        while len(sec) % 8:
            sec.append(0)

    def va(off: int) -> int:
        return BASE + SEC_RVA + off

    blob_off = {}
    for name, data in blobs.items():
        align()
        blob_off[name] = len(sec)
        sec += data
    rec_off = {}
    for name in sorted({n for g in groups for _, n in g} | set(loose)):
        align()
        rec_off[name] = len(sec)
        sec += struct.pack("<IIQII", len(blobs[name]), len(blobs[name]), va(blob_off[name]), 0, 0)
    for group in groups:
        align()
        sec += struct.pack("<II", len(group), 0)
        for tag, name in group:
            sec += struct.pack("<IIQ", tag, 0, va(rec_off[name]))
    align()
    sec += bytes(8)
    while len(sec) % 0x200:
        sec.append(0)

    pe = 0x80
    head = bytearray(SEC_RAW)
    head[:2] = b"MZ"
    head[0x3C:0x40] = struct.pack("<I", pe)
    head[pe : pe + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", head, pe + 4, 0x8664, 1, 0, 0, 0, 240, 0x22)
    opt = pe + 24
    struct.pack_into("<H", head, opt, 0x20B)
    struct.pack_into("<Q", head, opt + 24, BASE)
    struct.pack_into("<I", head, opt + 56, SEC_RVA + len(sec))
    table = opt + 240
    head[table : table + 8] = b".data\0\0\0"
    struct.pack_into("<IIIIIIHHI", head, table + 8, len(sec), SEC_RVA, len(sec), SEC_RAW, 0, 0, 0, 0, 0x4000_0040)
    return bytes(head) + bytes(sec)


def test_role(name: str, bundle: int, tag: int, payload: bytes) -> stage.Role:
    digest = hashlib.sha256(payload).hexdigest()
    return stage.Role(name, "test-pack", 0x1000 + tag, bundle, tag, 0x2, len(payload), len(payload), digest, digest)


PAYLOADS = {
    "x": bytes(range(0x40, 0x50)),  # 16 bytes
    "y": bytes(range(0x60, 0x78)),  # 24 bytes
    "z": bytes(range(0x80, 0xA0)),  # 32 bytes
}
TEST_ROLES = (
    test_role("bundled_x", 0x7000, 0x11, PAYLOADS["x"]),
    test_role("bundled_y", 0x7000, 0x22, PAYLOADS["y"]),
    test_role("standalone_z", 0, 0, PAYLOADS["z"]),
)


class SyntheticSelection(unittest.TestCase):
    """select() and pack_container() on a hand-built image; no NVIDIA bytes involved."""

    def select(self, blobs, groups, loose):
        pe = stage.PeImage(synthetic_pe(blobs, groups, loose))
        with mock.patch.object(stage, "ROLES", TEST_ROLES):
            return stage.select(pe)

    def test_complete_bundle_and_standalone_are_selected(self) -> None:
        selected, missing = self.select(PAYLOADS, [[(0x11, "x"), (0x22, "y")]], ["z"])
        self.assertEqual(missing, [])
        self.assertEqual([item.role.name for item in selected], ["bundled_x", "bundled_y", "standalone_z"])
        self.assertEqual([item.stored for item in selected], [PAYLOADS["x"], PAYLOADS["y"], PAYLOADS["z"]])

    def test_container_records_carry_the_role_fields(self) -> None:
        selected, _ = self.select(PAYLOADS, [[(0x11, "x"), (0x22, "y")]], ["z"])
        source = hashlib.sha256(b"source").digest()
        blob = stage.pack_container(source, selected)
        self.assertEqual(blob[:8], stage.MAGIC)
        version, count = struct.unpack_from("<II", blob, 8)
        self.assertEqual((version, count), (stage.VERSION, 3))
        self.assertEqual(blob[16:48], source)
        for index, item in enumerate(selected):
            base = stage.PREFIX + stage.RECORD * index
            descriptor, bundle, tag, decoded, stored, flags, offset, zero = struct.unpack_from("<8I", blob, base)
            role = item.role
            self.assertEqual(
                (descriptor, bundle, tag, decoded, stored, flags, zero),
                (role.descriptor, role.bundle, role.tag, role.decoded_size, len(item.stored), role.flags, 0),
            )
            self.assertEqual(offset % 8, 0)
            self.assertEqual(blob[offset : offset + stored], item.stored)
            self.assertEqual(blob[base + 32 : base + 64], hashlib.sha256(item.stored).digest())

    def test_a_group_missing_a_tag_is_not_accepted(self) -> None:
        selected, missing = self.select(PAYLOADS, [[(0x11, "x")]], ["y", "z"])
        self.assertEqual(missing, ["bundled_x", "bundled_y"])
        self.assertEqual([item.role.name for item in selected], ["standalone_z"])

    def test_a_group_with_an_extra_tag_is_not_accepted(self) -> None:
        blobs = dict(PAYLOADS, extra=bytes(range(0xB0, 0xC0)))
        _, missing = self.select(blobs, [[(0x11, "x"), (0x22, "y"), (0x33, "extra")]], ["z"])
        self.assertEqual(missing, ["bundled_x", "bundled_y"])

    def test_a_changed_payload_rejects_the_whole_bundle(self) -> None:
        blobs = dict(PAYLOADS)
        blobs["y"] = bytes([blobs["y"][0] ^ 0xFF]) + blobs["y"][1:]
        selected, missing = self.select(blobs, [[(0x11, "x"), (0x22, "y")]], ["z"])
        self.assertEqual(missing, ["bundled_x", "bundled_y"])
        self.assertEqual([item.role.name for item in selected], ["standalone_z"])

    def test_a_changed_standalone_payload_is_missing(self) -> None:
        blobs = dict(PAYLOADS)
        blobs["z"] = blobs["z"][:-1] + b"\xff"
        _, missing = self.select(blobs, [[(0x11, "x"), (0x22, "y")]], ["z"])
        self.assertEqual(missing, ["standalone_z"])

    def test_the_intact_group_wins_over_a_damaged_one_with_the_same_tags(self) -> None:
        bad = dict(PAYLOADS, x2=bytes([PAYLOADS["x"][0] ^ 0xFF]) + PAYLOADS["x"][1:])
        selected, missing = self.select(
            bad, [[(0x11, "x2"), (0x22, "y")], [(0x11, "x"), (0x22, "y")]], ["z"]
        )
        self.assertEqual(missing, [])
        self.assertEqual(selected[0].stored, PAYLOADS["x"])


def role_table_digest(roles) -> str:
    return hashlib.sha256("\n".join("|".join(map(str, role)) for role in roles).encode()).hexdigest()


# Test-only stand-ins for chip_roles("gp104"): the netlist-like role has no recorded stored digest.
GP104_TEST_ROLES = (TEST_ROLES[0], TEST_ROLES[1], TEST_ROLES[2]._replace(stored_sha256=None))


class ChipSelection(unittest.TestCase):
    def stage_synthetic(self, extra: List[str], blobs=PAYLOADS):
        """Runs main() on the synthetic image; returns (exit code, stderr, output bytes or None)."""
        with tempfile.TemporaryDirectory() as tmp:
            sys_path = Path(tmp) / "nvlddmkm.sys"
            sys_path.write_bytes(synthetic_pe(blobs, [[(0x11, "x"), (0x22, "y")]], ["z"]))
            out = Path(tmp) / "fw.bin"
            err = io.StringIO()
            chips = {"gp102": TEST_ROLES, "gp104": GP104_TEST_ROLES}
            with mock.patch.object(stage, "chip_roles", chips.__getitem__), redirect_stdout(
                io.StringIO()
            ), redirect_stderr(err):
                code = stage.main(["--sys", str(sys_path), "--out", str(out), *extra])
            return code, err.getvalue(), out.read_bytes() if out.exists() else None

    def test_the_gp102_table_is_unchanged(self) -> None:
        # Digest of the table before --chip existed: same roles, same order, same container.
        self.assertIs(stage.chip_roles("gp102"), stage.ROLES)
        self.assertEqual(
            role_table_digest(stage.ROLES), "b6f0da9e230bc8762bcdc89bb2c4835053ba171e5f7687bf664e2fb44c05cf9d"
        )

    def test_gp102_is_the_default(self) -> None:
        code, err, implicit = self.stage_synthetic([])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.stage_synthetic(["--chip", "gp102"]), (0, "", implicit))

    def test_gp104_shares_the_gp102_records_and_replaces_three(self) -> None:
        roles = stage.chip_roles("gp104")
        self.assertEqual(len(roles), 20)
        own = [role for role in roles if role not in stage.ROLES]
        self.assertEqual(
            [(role.name, role.descriptor) for role in own],
            [("gr_netlist", 0x11484F8), ("fecs_sig", 0x1148CC0), ("gpccs_sig", 0x1149E60)],
        )
        names = [role.name for role in roles]
        self.assertEqual(len(set(names)), len(names))
        # A tagged bundle is matched by its full tag set, so it is shared whole or not at all.
        for bundle in {role.bundle for role in roles if role.bundle}:
            self.assertEqual(
                {role for role in roles if role.bundle == bundle},
                {role for role in stage.ROLES if role.bundle == bundle},
            )
        # Neither the unsupported roles nor the GP102 records for them are staged.
        for name, _ in stage.UNSUPPORTED["gp104"]:
            prefix = name.rstrip("*")
            self.assertFalse([n for n in names if n.startswith(prefix) and n not in stage.GP104_SHARED])
        self.assertFalse({0x1140DD8, 0x1146F18} & {role.bundle for role in roles})

    def test_gp104_only_the_netlist_lacks_a_stored_digest(self) -> None:
        unknown = [role.name for role in stage.chip_roles("gp104") if role.stored_sha256 is None]
        self.assertEqual(unknown, ["gr_netlist"])
        self.assertFalse([role.name for role in stage.ROLES if role.stored_sha256 is None])

    def test_gp104_fails_and_writes_nothing_while_roles_are_unsupported(self) -> None:
        code, err, blob = self.stage_synthetic(["--chip", "gp104"])
        self.assertEqual((code, blob), (1, None))
        self.assertIn("acr_unload_*", err)
        self.assertIn("scrubber_*", err)

    def test_gp104_allow_incomplete_writes_the_container(self) -> None:
        code, err, blob = self.stage_synthetic(["--chip", "gp104", "--allow-incomplete"])
        self.assertEqual(code, 0)
        self.assertIn("acr_unload_*", err)
        self.assertEqual(struct.unpack_from("<I", blob, 12)[0], 3)

    def test_allow_incomplete_does_not_accept_a_missing_record(self) -> None:
        blobs = dict(PAYLOADS, z=PAYLOADS["z"][:-1] + b"\xff")
        code, err, blob = self.stage_synthetic(["--chip", "gp104", "--allow-incomplete"], blobs)
        self.assertEqual((code, blob), (1, None))
        self.assertIn("standalone_z", err)

    def test_without_a_stored_digest_the_stored_size_still_counts(self) -> None:
        pe = stage.PeImage(synthetic_pe(PAYLOADS, [[(0x11, "x"), (0x22, "y")]], ["z"]))
        self.assertEqual(stage.select(pe, GP104_TEST_ROLES)[1], [])
        other_size = GP104_TEST_ROLES[2]._replace(stored_size=31)
        self.assertEqual(stage.select(pe, (*GP104_TEST_ROLES[:2], other_size))[1], ["standalone_z"])


@unittest.skipUnless(os.environ.get("NV_WIN_PASCAL_SYS"), "NV_WIN_PASCAL_SYS not set")
class RealDriverDiscovery(unittest.TestCase):
    """Discovery picks the intact package over a damaged newer one; output is unchanged."""

    def test_discovered_container_matches_explicit_sys(self) -> None:
        real = Path(os.environ["NV_WIN_PASCAL_SYS"])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            explicit = base / "explicit.bin"
            self.assertEqual(run_main(["--sys", str(real), "--out", str(explicit)]), 0)

            root = base / "Windows"
            paths = make_windows_tree(root, [PACKAGE_A, PACKAGE_B])
            shutil.copyfile(real, paths[PACKAGE_A])
            # PACKAGE_B sorts newest but has one byte of the first role's stored payload flipped.
            first = stage.load_source(real).selected[0].record
            damaged = bytearray(real.read_bytes())
            damaged[first.data_offset] ^= 0xFF
            paths[PACKAGE_B].write_bytes(bytes(damaged))
            self.assertTrue(stage.load_source(paths[PACKAGE_B]).missing)

            with mock.patch.dict(os.environ, {"SystemRoot": str(root)}):
                self.assertEqual(run_main([]), 0)
            discovered = root / "System32" / "drivers" / "pascal_gp10x.bin"
            self.assertEqual(
                hashlib.sha256(discovered.read_bytes()).hexdigest(),
                hashlib.sha256(explicit.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
