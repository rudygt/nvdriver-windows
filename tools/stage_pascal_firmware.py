#!/usr/bin/env python3
"""Stage Pascal (GP10x) pre-GSP firmware from the user's installed R580 nvlddmkm.sys.

Reads the stock NVIDIA R580 Windows kernel driver already installed on this
machine (DriverStore `nv_dispi.inf_amd64_*\\nvlddmkm.sys`, or `--sys PATH`),
finds the GP10x falcon firmware records that the nvdriver Linux GP102 path
loads (the complete GP102 set, nothing from linux-firmware), and writes them,
still in their stored (packed) form, into one `NVRSFW01` container at
`%SystemRoot%\\System32\\drivers\\pascal_gp10x.bin` (`--out` to change).

Both defaults (the DriverStore that is searched and the output path) are
derived from the `SystemRoot` environment variable, so they follow the active
Windows installation; the kernel loader reads the same
`\\SystemRoot\\System32\\drivers\\pascal_gp10x.bin`. `--sys`,
`--driver-store` and `--out` override them independently. When the DriverStore
holds several `nv_dispi.inf_amd64_*` packages, automatic discovery uses the
newest-sorted one that carries every required role.

`--chip` selects the card: `gp102` (GTX 1080 Ti, the default) or `gp104`
(GTX 1080 / 1070). The kernel loader reads one file, so the container of one chip
replaces that of the other at the default path. See "GP104" below for
its ACR images.

Nothing proprietary lives in this repository or in this script: the role table
below holds only sizes, descriptor/bundle/tag identifiers and SHA-256 digests.
The firmware bytes come from the user's own driver at staging time.

Selection
---------
Every role is identified by the SHA-256 of its decoded payload (and of its
stored bytes). The digests were taken from the records that
`nvdriver/tools/extract_gv100_firmware.py` writes for the Linux 580.178.04
packs:

  gp107-acr.fw, gp107-pmu.fw, gp10x.fw   the NVIDIA-sourced packs production
                                         nvdriver requests for GP102 (22 roles)
  gp102-gr.fw                            GP102 GR netlist and FECS/GPCCS boot
                                         loaders, metadata, LSF signatures (7)
  gp102-r580-l2.fw                       acr/bl, acr/ucode_unload and
                                         nvdec/scrubber bundles (14 roles; its
                                         two unload_bl records are already in
                                         gp10x.fw and are not repeated)

The last two replace everything the Linux GP102 path otherwise reads from
linux-firmware `nvidia/gp102/*` (bench/gp102-r580-gr, run end to end on two
GTX 1080 Ti with the Linux driver). Windows 582.78 carries byte-identical
stored bytes for all 43 records.

All records go into one container. Descriptors are unique across the five
Linux packs, so `descriptor()` and `tagged(bundle, tag)` lookups return the same
record as in the pack it came from.

Records that belong to a tagged bundle are only accepted from a BINDATA
archive group that holds exactly the same tags with the same payloads, so the
4-byte ACR patch words and the two identical 24-byte boot-loader headers are
resolved by their bundle, not by content alone. If any role is missing the
script fails and lists the missing roles; nothing is written.

GP104
-----
GP104 has its own GR netlist and FECS/GPCCS signatures and shares the boot
loaders, SEC2 LS, acr/bl, acr/unload_bl and nvdec/scrubber with GP102. The
driver has three pairs of ACR load and unload images for it and picks one at
run time (Linux 580.178.04, _nv016905rm; bound by _nv005947rm for HAL 0x1f):

  pair      load       unload                  condition
  scratch   0x11418c8  0x1140e40               register 0x10e5f8 & 0xf00000
                                               (_nv016734rm; GP104 only)
  display   0x1141860  0x1140dd8 (acr_unload)  the display falcon 0x627000 is not
                                               halted or CPUCTL bit 6 is set, behind a
                                               fuse query (_nv016737rm)
  default   0x1143150  0x11413c0 + 0x11410e8   neither
            (acr_load)

The first match wins. All three pairs are staged, because the registers can only
be read on the card. The GP102 set mixes the default load with the display
unload image; no GP104 has run any of these R580 pairs under this driver.

"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

MAGIC = b"NVRSFW01"
VERSION = 1
PREFIX = 48
RECORD = 64
OUT_NAME = "pascal_gp10x.bin"
DRIVER_STORE_PACKAGES = "nv_dispi.inf_amd64_*"
# nvlddmkm.sys of 582.78 (R580 WDDM), the build the role table was verified against.
KNOWN_SOURCES = {
    "ae93846067fbb17327d0fc970ce23c533922e811199830d5ac469523c9ca78a3": "582.78",
}
MAX_DECODED = 64 << 20


class Role(NamedTuple):
    name: str
    pack: str  # Linux 580.178.04 pack the record comes from
    descriptor: int
    bundle: int
    tag: int
    flags: int  # Linux pack flags; bit 0 = raw DEFLATE
    decoded_size: int
    stored_size: int
    decoded_sha256: str
    # None: never recorded. The decoded digest and the stored size decide then.
    stored_sha256: Optional[str]


# fmt: off
ROLES: Tuple[Role, ...] = (
    # gp107-acr.fw: HS ACR load bundle (OBJACR+0x1f0 -> _nv016888rm), production records
    Role("acr_load_image", "gp107-acr", 0x114fcb0, 0x1143150, 0x23, 0xb, 17152, 7572,
         "8e5a8fcce81f04947b20d86a7a0071e99c7687ca04f734a110e31a98c8c99fae",
         "4ad78b9089dfe97d2c65a34cb92ed0af5d5cb18e54d91f5cf66f0197324a8210"),
    Role("acr_load_layout", "gp107-acr", 0x114fcc8, 0x1143150, 0x18, 0xb, 36, 27,
         "910c2d7e54eb756119b14bba4d8df08a7e961540a92988824ad8669264da3865",
         "5e75398493b121c699dd1e5040b9fabaa89727ce13700e165c19db8f939ef9d6"),
    Role("acr_load_sig_prod", "gp107-acr", 0x114fce0, 0x1143150, 0x3d, 0xa, 16, 16,
         "600638cf0bb29349d07ec773c06f0ee23e46a13c534f4375d0241944b9464870",
         "600638cf0bb29349d07ec773c06f0ee23e46a13c534f4375d0241944b9464870"),
    Role("acr_load_sig_debug", "gp107-acr", 0x114fcf8, 0x1143150, 0x39, 0xa, 16, 16,
         "ca58ad2a46730c4c1bb37b3dcb435608258c2f29ee78bf5fd70c44c0dcdd8030",
         "ca58ad2a46730c4c1bb37b3dcb435608258c2f29ee78bf5fd70c44c0dcdd8030"),
    Role("acr_load_patch_location", "gp107-acr", 0x114fd10, 0x1143150, 0x3b, 0xa, 4, 4,
         "da9d1ddace61f318ab9d1f034cfedbb61f700f7f693a8370f06c8efe969db576",
         "da9d1ddace61f318ab9d1f034cfedbb61f700f7f693a8370f06c8efe969db576"),
    Role("acr_load_patch_index", "gp107-acr", 0x114fd28, 0x1143150, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    # gp107-pmu.fw: LS falcon images for the WPR image (PMU, SEC2, DPU, NVDEC)
    Role("pmu_ls_layout", "gp107-pmu", 0x114f680, 0x1143768, 0x12, 0xb, 940, 679,
         "02f2af6553e42fa4cdb07613799cff5a3abd62056bf59685806f910e68b6733a",
         "449f2f06fb2be12f385929d28568bf0d2a43d9d3deb360bdcf78ca32d0ed783c"),
    Role("pmu_ls_image", "gp107-pmu", 0x114f698, 0x1143768, 0x23, 0xb, 300288, 126032,
         "2980c0eea45a0bfcb93a5138b8ab222826e8248672672caef2a88b6eb0a45b5f",
         "415acfa73655773a6149d6ac56d57b1d450afce9278d3ce79ff64819c4010d52"),
    Role("pmu_ls_sig", "gp107-pmu", 0x114b120, 0, 0, 0x2, 192, 192,
         "5f61eef8f1749300e248e7d5aa196d7abfc106d38ee00f3a4a924c9cb32211b5",
         "5f61eef8f1749300e248e7d5aa196d7abfc106d38ee00f3a4a924c9cb32211b5"),
    Role("sec2_ls_image", "gp107-pmu", 0x1153af0, 0x11404c8, 0x23, 0xb, 221440, 88529,
         "7b30debec1182643fd91aa003e8aa3b026a00058e22e3c6f9ada86ed8990868b",
         "0e4acfa12e6c7c0663ad3f5aa794f7f9498576323959a2bc37e0e5835c84dd0b"),
    Role("sec2_ls_desc", "gp107-pmu", 0x1153b08, 0x11404c8, 0x12, 0xb, 656, 322,
         "671429aebb50b2e4b01e8677528b4db1a86edaa3d8a5af0a74b7ab1af5d75d30",
         "1207080e328dc079380be8e56e417f93aab9522fd4712f6449c3cd6cb7a65acc"),
    Role("sec2_ls_sig", "gp107-pmu", 0x1153b20, 0x11404c8, 0x27, 0x2, 192, 192,
         "8403cfdb08fdc589fa671a12483709803a74fac25470decdd9667c42f6de35a8",
         "8403cfdb08fdc589fa671a12483709803a74fac25470decdd9667c42f6de35a8"),
    Role("dpu_ls_image", "gp107-pmu", 0x114c278, 0x1146300, 0x23, 0xb, 72960, 36474,
         "8583d25676bd139e41b1577aa2c47eec4b60e82433b84bece1527dc09fe975b2",
         "5cede973ba331c83a0b1a84b313374682f6069b674c0e3ea83f012dd5b356fdd"),
    Role("dpu_ls_desc", "gp107-pmu", 0x114c290, 0x1146300, 0x12, 0xb, 660, 345,
         "d7ae0867df759ae7f075c144170f3e827e3d7109e6f8fdce0faca255803bffa8",
         "e2a92eed7e12b13713673e45021762770cc4e3d360d6ba8dc51ac614225fe4c7"),
    Role("dpu_ls_sig", "gp107-pmu", 0x1147a60, 0, 0, 0x2, 192, 192,
         "4fb3739cb2d346f9759e4f8d8ce6535e84ed3b1db1899ebfe7bf255c850e5d0e",
         "4fb3739cb2d346f9759e4f8d8ce6535e84ed3b1db1899ebfe7bf255c850e5d0e"),
    Role("nvdec_ls_image", "gp107-pmu", 0x11471c0, 0, 0, 0xb, 230144, 105082,
         "1a162e65094f5e8cdf70166d8ee6468e132ccf47b703c29ea2a37d453f791fab",
         "729915443c2d1767cd888341ead3e7d1c35fc29d4b90a8f3bda8a41bc67780af"),
    Role("nvdec_ls_desc", "gp107-pmu", 0x1147190, 0, 0, 0xb, 364, 172,
         "74033e44dc5a6eb8f9dae15aae4a408fbbec26b220100bdadcc16f0ec5a4090d",
         "3a4c09eb2efd885753ce310094fd8dcf404c87c5789f8f1402152d8479b35238"),
    Role("nvdec_ls_sig", "gp107-pmu", 0x11475f8, 0, 0, 0x2, 192, 192,
         "684f8d4047b911015f9e4277494856ecda03aea4bdc22dc07f4a3bca5f1e4c16",
         "684f8d4047b911015f9e4277494856ecda03aea4bdc22dc07f4a3bca5f1e4c16"),
    # gp10x.fw (legacy pre-GSP pack) records not already above: PMU HS boot loaders
    Role("pmu_hs_bl_header", "gp10x", 0x114fad0, 0x1143308, 0x12, 0x2, 24, 24,
         "dbae064d7b4d30f8575eb51a00ad577776306c3cfb0170a6634febf6a547b7bc",
         "dbae064d7b4d30f8575eb51a00ad577776306c3cfb0170a6634febf6a547b7bc"),
    Role("pmu_hs_bl_code", "gp10x", 0x114fae8, 0x1143308, 0x23, 0xb, 768, 292,
         "81e2456df54fe36c36c92b41a054793facc852436ed4b96012b845080b1a9260",
         "329d01fd15bd95be637b374429e981ebf4b811bb498e8ae9b44bf0999c4e6533"),
    Role("acr_unload_bl_header", "gp10x", 0x114fb00, 0x11432e0, 0x12, 0x2, 24, 24,
         "dbae064d7b4d30f8575eb51a00ad577776306c3cfb0170a6634febf6a547b7bc",
         "dbae064d7b4d30f8575eb51a00ad577776306c3cfb0170a6634febf6a547b7bc"),
    Role("acr_unload_bl_code", "gp10x", 0x114fb18, 0x11432e0, 0x23, 0xb, 768, 303,
         "18328b687f89e21857dddffc7ed8d41b6554367b95660af0b158e9dd3bba8293",
         "ea3086fd925c20a9c91cc554fa93ce61c9287b9ece2ee09a2959c0edbc992a7b"),
    # gp102-gr.fw: GP102 (chip HAL 0x1e) GR LS firmware, selected directly by descriptor.
    # GR +0x12b0 -> netlist (FECS/GPCCS code+data in regions 1/0/3/2, sw_* tables in 4-7);
    # FECS +0x130/+0x138/+0xb8 and GPCCS +0x140/+0x148/+0xc8 -> loader, metadata, signature.
    Role("gr_netlist", "gp102-gr", 0x11482d0, 0, 0, 0xb, 90504, 34212,
         "0cdb9b0c351dd24a2ab4d0c493384d37151375b6cf649e2743ec193a6807f436",
         "08c047c5f61309cd92dc58f4454b483ff528ee13496da74e945c06966ed1d604"),
    Role("fecs_bl", "gp102-gr", 0x11492f0, 0, 0, 0xb, 512, 200,
         "a350776acb6d80ac30594f962aa6e02f9ae8080960773914648aeae7aadc504c",
         "5103b032b721c889965053038e25196d220330eb67f0e433cbb520952406f196"),
    Role("fecs_bl_desc", "gp102-gr", 0x11493f8, 0, 0, 0x2, 24, 24,
         "b84cbd2a302f66b68073378c9a9989ef22b4e0e6771263c2b5478d1072b9a011",
         "b84cbd2a302f66b68073378c9a9989ef22b4e0e6771263c2b5478d1072b9a011"),
    Role("fecs_sig", "gp102-gr", 0x1148ae0, 0, 0, 0x2, 192, 192,
         "b344315ce4f60ab5541349b222df47d5235a95795f6f92a163a9fa6e814b0d37",
         "b344315ce4f60ab5541349b222df47d5235a95795f6f92a163a9fa6e814b0d37"),
    Role("gpccs_bl", "gp102-gr", 0x114a478, 0, 0, 0xb, 512, 199,
         "7f78dd896c0efef9eac0c2db7e7f9f10682394b5a16478a306ab7188aeea9e39",
         "85ed3f85a9b72750fd13c59e68c5242e22ed90229a38e5836659791505946fbd"),
    Role("gpccs_bl_desc", "gp102-gr", 0x114a568, 0, 0, 0x2, 24, 24,
         "8dfd044c4ebd59782df05899d29447161e388adfa935e1d1bfe5b516b14d23ae",
         "8dfd044c4ebd59782df05899d29447161e388adfa935e1d1bfe5b516b14d23ae"),
    Role("gpccs_sig", "gp102-gr", 0x1149c98, 0, 0, 0x2, 192, 192,
         "76a023f9dc2a69895a3878b3f2d3f29767d97720803ff3280400e5a61a76065a",
         "76a023f9dc2a69895a3878b3f2d3f29767d97720803ff3280400e5a61a76065a"),
    # gp102-r580-l2.fw: SEC2 +0x3a0 HS boot loader bundle (acr/bl)
    Role("acr_bl_code", "gp102-r580-l2", 0x1153d60, 0x11401d8, 0x23, 0xb, 768, 303,
         "f21f1cfbb8fffa8067685314367fc4c50f3f84dd99eda7c19db4292d9269b9d9",
         "915b865b03c81a41f2682fbcea0788127a408972186ad2eabab39db59f6840a4"),
    Role("acr_bl_header", "gp102-r580-l2", 0x1153d78, 0x11401d8, 0x12, 0x2, 24, 24,
         "3196d0c5e8817736651f0d888951d4f7aca10dfa4dedd908bac760e8c3335faf",
         "3196d0c5e8817736651f0d888951d4f7aca10dfa4dedd908bac760e8c3335faf"),
    # gp102-r580-l2.fw: OBJACR +0x308 HS unload bundle (acr/ucode_unload)
    Role("acr_unload_image", "gp102-r580-l2", 0x1152e48, 0x1140dd8, 0x23, 0xb, 2816, 1775,
         "c957f3876bf0bed1229140cb7cb7bc364bb0d4456e8a4a5c8d5cc9ac7a13f7a3",
         "e886fc905b7d129be427c2624e692d90dad4133ae3e031beef366aa3e434ad95"),
    Role("acr_unload_layout", "gp102-r580-l2", 0x1152e60, 0x1140dd8, 0x18, 0xb, 36, 25,
         "6d7e899c576031f4b7c8449d3ad72e764f8f6ae6624d8e075e245e175e0b1cd8",
         "0ad38039513d68e743c53bb52574637eb084f39bc1bc32a7a5fc11ab0f32c6cc"),
    Role("acr_unload_sig_prod", "gp102-r580-l2", 0x1152e78, 0x1140dd8, 0x3d, 0xa, 16, 16,
         "d970abff09af139e9b16d6f0842d783ef4e01b8f789a5432b6ceb609e7586d1e",
         "d970abff09af139e9b16d6f0842d783ef4e01b8f789a5432b6ceb609e7586d1e"),
    Role("acr_unload_sig_debug", "gp102-r580-l2", 0x1152e90, 0x1140dd8, 0x39, 0xa, 16, 16,
         "fa79fe7e2fc5c64a9ebda456ca0ed20bc1aa5be4fbe2d977c4e8884d945aa4a4",
         "fa79fe7e2fc5c64a9ebda456ca0ed20bc1aa5be4fbe2d977c4e8884d945aa4a4"),
    Role("acr_unload_patch_location", "gp102-r580-l2", 0x1152ea8, 0x1140dd8, 0x3b, 0xa, 4, 4,
         "f4655d86259e078f8fcd27d2c9da5af6cff89c68b655e861aa523730bf7b05e7",
         "f4655d86259e078f8fcd27d2c9da5af6cff89c68b655e861aa523730bf7b05e7"),
    Role("acr_unload_patch_index", "gp102-r580-l2", 0x1152ec0, 0x1140dd8, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    # gp102-r580-l2.fw: OBJBSP +0x260 NVDEC HS bundle (nvdec/scrubber; 0xe prod, 0xd debug)
    Role("scrubber_image", "gp102-r580-l2", 0x114b318, 0x1146f18, 0x23, 0xb, 3584, 2038,
         "c581260c32738792a606c437d4b25b55014de6969f7d3aa084a54d3a5e434dc2",
         "ad1661372038246349529276eb3feb70c4d1acb78e4e8f99d1aa3fbc3bba7d8b"),
    Role("scrubber_layout", "gp102-r580-l2", 0x114b330, 0x1146f18, 0x18, 0xb, 36, 25,
         "d9742ed92f02dcaa5cf2f4e35aeefa509daddbfe39ec0e22342c6c07f3098d84",
         "00e66cbbcedac5f27f1a7baf8cc0dbb5351856af909451089d8dd6594b8409f4"),
    Role("scrubber_patch_location", "gp102-r580-l2", 0x114b348, 0x1146f18, 0x31, 0xa, 4, 4,
         "adc671d807e961c3ca7feeed16a7be28f816664fd7932c9202ba6640df96e6db",
         "adc671d807e961c3ca7feeed16a7be28f816664fd7932c9202ba6640df96e6db"),
    Role("scrubber_patch_index", "gp102-r580-l2", 0x114b360, 0x1146f18, 0x32, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    Role("scrubber_sig_debug", "gp102-r580-l2", 0x114b378, 0x1146f18, 0xd, 0xa, 16, 16,
         "f25c2b207901a0db3885f59cdde8e465aba8bb827e6a91335cacf5a34c8f783c",
         "f25c2b207901a0db3885f59cdde8e465aba8bb827e6a91335cacf5a34c8f783c"),
    Role("scrubber_sig_prod", "gp102-r580-l2", 0x114b390, 0x1146f18, 0xe, 0xa, 16, 16,
         "86137d85fb8abe8b37338815a849562e71e4216ccb0fc008934d517b69797647",
         "86137d85fb8abe8b37338815a849562e71e4216ccb0fc008934d517b69797647"),
)
# fmt: on

# GP104 (chip HAL 0x1f). All values were read from the Linux 580.178.04 nv-kernel.o_binary.
# The acr_* records are the ACR pairs of the "GP104" section above that GP102 does not have
# or does not stage.
# fmt: off
GP104_ONLY: Tuple[Role, ...] = (
    Role("gr_netlist", "gp104-runtime", 0x11484f8, 0, 0, 0xb, 90552, 34136,
         "0cfca0632f33f37d92261e2e833cf311d12a5264458148780dba2c6c1c9d27da",
         "06eff98e5b6adff0b8fed3ef1c57e9bb3ce9f5df378ee606ca66bf3675458a9e"),
    Role("fecs_sig", "gp104-runtime", 0x1148cc0, 0, 0, 0x2, 192, 192,
         "bdb7d23cd0d85354377eb65d7343549e83df23c71beb0b0bdcfb77082bfe9a16",
         "bdb7d23cd0d85354377eb65d7343549e83df23c71beb0b0bdcfb77082bfe9a16"),
    Role("gpccs_sig", "gp104-runtime", 0x1149e60, 0, 0, 0x2, 192, 192,
         "452d32671ff1b40e68e1600db23875b11335c55fda7808e4d77f8f70eda5d356",
         "452d32671ff1b40e68e1600db23875b11335c55fda7808e4d77f8f70eda5d356"),
    # 0x11413c0 and 0x11410e8
    Role("acr_unload_default_image", "gp104-runtime", 0x11526c8, 0x11413c0, 0x23, 0xb, 5376, 2524,
         "b8876180983669a0a8bb67c29112065ba89808e9c366c625592a70d166606e70",
         "35ef92b3367ca40e6ba0f6f4517c7a8a1d5586a93c5034cb37d33e1e540898fc"),
    Role("acr_unload_default_layout", "gp104-runtime", 0x11526e0, 0x11413c0, 0x18, 0xb, 36, 27,
         "63d710d584b2ea22c3a947ec0a543632ffcb16e0fd79cc798d4ddf984f3d9722",
         "d9a613e9bd1788e60dbb604bee69b64bab023b873dda5dc781a2dc0c1b3735fe"),
    Role("acr_unload_default_sig_prod", "gp104-runtime", 0x1152a58, 0x11410e8, 0x3d, 0xa, 16, 16,
         "efb0c43b297b1da4b6d2b425735cbb28ada9e2ace57010afaa092ddd48b7bbbf",
         "efb0c43b297b1da4b6d2b425735cbb28ada9e2ace57010afaa092ddd48b7bbbf"),
    Role("acr_unload_default_sig_debug", "gp104-runtime", 0x1152a70, 0x11410e8, 0x39, 0xa, 16, 16,
         "e30d909f96a98dcb2a61bb323f1c53c874ff09411e4ea20817ec69d1976916a4",
         "e30d909f96a98dcb2a61bb323f1c53c874ff09411e4ea20817ec69d1976916a4"),
    Role("acr_unload_default_patch_location", "gp104-runtime", 0x1152a88, 0x11410e8, 0x3b, 0xa, 4, 4,
         "60e6c07f6e1c8aa020f15830d9996a8edba1ea3bbeca39ea6e1206408fc2ed39",
         "60e6c07f6e1c8aa020f15830d9996a8edba1ea3bbeca39ea6e1206408fc2ed39"),
    Role("acr_unload_default_patch_index", "gp104-runtime", 0x1152aa0, 0x11410e8, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    # 0x11418c8
    Role("acr_load_scratch_image", "gp104-runtime", 0x1151f78, 0x11418c8, 0x23, 0xb, 15616, 6678,
         "109f9717b3d3c0412427d76354daef6c3c09d3088948bfa755c1f7001e8f049c",
         "5c1c7fc96d11762b4bed30ea8aff17886104aec0834606e397aacf3e826bbc0e"),
    Role("acr_load_scratch_layout", "gp104-runtime", 0x1151f90, 0x11418c8, 0x18, 0xb, 36, 27,
         "65d2537037e984031160801477cf4f1bafee6700f618ce09b2d6264c678dcdfc",
         "f55fd9de9a5901b092fb0cbeb9b39d34727e6b4bf32d0973147a8e3b77459eab"),
    Role("acr_load_scratch_sig_prod", "gp104-runtime", 0x1151fa8, 0x11418c8, 0x3d, 0xa, 16, 16,
         "524c77d3ce41e0129429e8df7fc92ddd1207ef0948a46f00a39496da80809c5e",
         "524c77d3ce41e0129429e8df7fc92ddd1207ef0948a46f00a39496da80809c5e"),
    Role("acr_load_scratch_sig_debug", "gp104-runtime", 0x1151fc0, 0x11418c8, 0x39, 0xa, 16, 16,
         "6faf7bb3b27a980151941c7148d0d43f522a4a3008749a8ec961117e21f77fc5",
         "6faf7bb3b27a980151941c7148d0d43f522a4a3008749a8ec961117e21f77fc5"),
    Role("acr_load_scratch_patch_location", "gp104-runtime", 0x1151fd8, 0x11418c8, 0x3b, 0xa, 4, 4,
         "312df5bf4cc172014752738134df938ac8ea9284b3d578eab0c0fde640ffbd19",
         "312df5bf4cc172014752738134df938ac8ea9284b3d578eab0c0fde640ffbd19"),
    Role("acr_load_scratch_patch_index", "gp104-runtime", 0x1151ff0, 0x11418c8, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    # 0x1140e40
    Role("acr_unload_scratch_image", "gp104-runtime", 0x1152db8, 0x1140e40, 0x23, 0xb, 2816, 1750,
         "46342c2f3fa6eadc16b2ddb633aa23904e968fd291f00757b75e81237e0ed612",
         "e7fd0f7eda94cba1142dfae462db41219ada9bcf19fa971070061d2844a1f35c"),
    Role("acr_unload_scratch_layout", "gp104-runtime", 0x1152dd0, 0x1140e40, 0x18, 0xb, 36, 25,
         "6d7e899c576031f4b7c8449d3ad72e764f8f6ae6624d8e075e245e175e0b1cd8",
         "0ad38039513d68e743c53bb52574637eb084f39bc1bc32a7a5fc11ab0f32c6cc"),
    Role("acr_unload_scratch_sig_prod", "gp104-runtime", 0x1152de8, 0x1140e40, 0x3d, 0xa, 16, 16,
         "b3ac3748161bcff28229cc78367f91e418d1fccaf06929e201e330ce8a754f72",
         "b3ac3748161bcff28229cc78367f91e418d1fccaf06929e201e330ce8a754f72"),
    Role("acr_unload_scratch_sig_debug", "gp104-runtime", 0x1152e00, 0x1140e40, 0x39, 0xa, 16, 16,
         "03b67d9dfa9ad06d40bf5e5f642f346f6abe308ec6b9275959298bf1f1161ef2",
         "03b67d9dfa9ad06d40bf5e5f642f346f6abe308ec6b9275959298bf1f1161ef2"),
    Role("acr_unload_scratch_patch_location", "gp104-runtime", 0x1152e18, 0x1140e40, 0x3b, 0xa, 4, 4,
         "f4655d86259e078f8fcd27d2c9da5af6cff89c68b655e861aa523730bf7b05e7",
         "f4655d86259e078f8fcd27d2c9da5af6cff89c68b655e861aa523730bf7b05e7"),
    Role("acr_unload_scratch_patch_index", "gp104-runtime", 0x1152e30, 0x1140e40, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
    # 0x1141860
    Role("acr_load_display_image", "gp104-runtime", 0x1152008, 0x1141860, 0x23, 0xb, 16640, 7294,
         "b03fcb3095f6fe336dbd83f3140953e1df4f57f7f1cd25829bef8e7d25e50670",
         "3ecf0e5d8f1175c630be40d61c81515e10b921f820b6d194c93e94d51c32efe1"),
    Role("acr_load_display_layout", "gp104-runtime", 0x1152020, 0x1141860, 0x18, 0xb, 36, 27,
         "36c28f92af5434521a95a0e4aa3bd3581862097b6d9d1d66d594b550c2eba7ce",
         "0446b9f54396cbd68b576e98f13ee932f2cc08488b7d3b603784971ec1df21ac"),
    Role("acr_load_display_sig_prod", "gp104-runtime", 0x1152038, 0x1141860, 0x3d, 0xa, 16, 16,
         "95a09807a641407e96e3bbc2d8e245f3317400fd9b7ff6d41f63742e98386007",
         "95a09807a641407e96e3bbc2d8e245f3317400fd9b7ff6d41f63742e98386007"),
    Role("acr_load_display_sig_debug", "gp104-runtime", 0x1152050, 0x1141860, 0x39, 0xa, 16, 16,
         "ab2c7bc462fad7cc90a43557b0e04934f71edf4ba688c63f7c4610df6edfd82d",
         "ab2c7bc462fad7cc90a43557b0e04934f71edf4ba688c63f7c4610df6edfd82d"),
    Role("acr_load_display_patch_location", "gp104-runtime", 0x1152068, 0x1141860, 0x3b, 0xa, 4, 4,
         "0ce8c4b562c5ce2df3b2594a0cd35260bb8d883b3e453ec03c30f9f7ad5b2d1c",
         "0ce8c4b562c5ce2df3b2594a0cd35260bb8d883b3e453ec03c30f9f7ad5b2d1c"),
    Role("acr_load_display_patch_index", "gp104-runtime", 0x1152080, 0x1141860, 0x3a, 0xa, 4, 4,
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
         "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119"),
)
# fmt: on
# GP102 records the GP104 path loads as well, in the order of `Gp104Role::ALL`.
GP104_SHARED = (
    "acr_load_image", "acr_load_layout", "acr_load_sig_prod", "acr_load_sig_debug",
    "acr_load_patch_location", "acr_load_patch_index",
    "sec2_ls_image", "sec2_ls_desc", "sec2_ls_sig",
    "acr_unload_bl_header", "acr_unload_bl_code",
    "fecs_bl", "fecs_bl_desc", "gpccs_bl", "gpccs_bl_desc",
    "acr_bl_code", "acr_bl_header",
    "acr_unload_image", "acr_unload_layout", "acr_unload_sig_prod", "acr_unload_sig_debug",
    "acr_unload_patch_location", "acr_unload_patch_index",
    "scrubber_image", "scrubber_layout", "scrubber_patch_location", "scrubber_patch_index",
    "scrubber_sig_debug", "scrubber_sig_prod",
)


def chip_roles(chip: str) -> Tuple[Role, ...]:
    """The records staged for one chip, in container order."""
    if chip == "gp102":
        return ROLES
    by_name = {role.name: role for role in ROLES}
    return tuple(by_name[name] for name in GP104_SHARED) + GP104_ONLY


CHIP_LABEL = {"gp102": "GP10x/GP102", "gp104": "GP104"}


class Storage(NamedTuple):
    offset: int  # file offset of the storage record
    va: int
    decoded_size: int
    stored_size: int
    data_offset: int
    flags: int


class PeImage:
    def __init__(self, data: bytes) -> None:
        try:
            self._parse(data)
        except struct.error:
            # A header that passes the first checks but ends early.
            raise ValueError("not a PE image (truncated headers)") from None

    def _parse(self, data: bytes) -> None:
        if len(data) < 0x40 or data[:2] != b"MZ":
            raise ValueError("not a PE image (no MZ header)")
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if pe + 24 > len(data) or data[pe : pe + 4] != b"PE\0\0":
            raise ValueError("not a PE image (no PE signature)")
        nsec = struct.unpack_from("<H", data, pe + 6)[0]
        opt_size = struct.unpack_from("<H", data, pe + 20)[0]
        if struct.unpack_from("<H", data, pe + 24)[0] != 0x20B:
            raise ValueError("not a PE32+ image")
        self.image_base = struct.unpack_from("<Q", data, pe + 24 + 24)[0]
        self.image_size = struct.unpack_from("<I", data, pe + 24 + 56)[0]
        self.data = data
        self.sections: List[Tuple[str, int, int, int, int, int]] = []
        table = pe + 24 + opt_size
        for i in range(nsec):
            o = table + 40 * i
            name = data[o : o + 8].rstrip(b"\0").decode("ascii", "replace")
            vsize, rva, rsize, raw = struct.unpack_from("<IIII", data, o + 8)
            chars = struct.unpack_from("<I", data, o + 36)[0]
            self.sections.append((name, rva, vsize, raw, rsize, chars))

    def va_to_off(self, va: int) -> Optional[int]:
        rva = va - self.image_base
        for _, srva, vsize, raw, rsize, _ in self.sections:
            # Only bytes backed by the file can hold stored firmware.
            if srva <= rva < srva + min(max(vsize, 1), rsize):
                return raw + (rva - srva)
        return None

    def off_to_va(self, off: int) -> Optional[int]:
        for _, srva, _, raw, rsize, _ in self.sections:
            if raw <= off < raw + rsize:
                return self.image_base + srva + (off - raw)
        return None


def scan_pointers(pe: PeImage) -> List[Tuple[int, int]]:
    """(file offset, value) of every 8-byte aligned in-image pointer in data sections."""
    lo, hi = pe.image_base, pe.image_base + pe.image_size
    found: List[Tuple[int, int]] = []
    for _, _, _, raw, rsize, chars in pe.sections:
        if chars & 0x20 or rsize == 0:  # skip code
            continue
        end = min(raw + rsize, len(pe.data)) & ~7
        view = memoryview(pe.data)[raw & ~7 : end]
        for index, (value,) in enumerate(struct.iter_unpack("<Q", view)):
            if lo <= value < hi:
                found.append(((raw & ~7) + 8 * index, value))
    return found


def find_storage(pe: PeImage, pointers: List[Tuple[int, int]]) -> Dict[int, Storage]:
    """Storage records keyed by their VA: the data pointer sits at record + 8."""
    records: Dict[int, Storage] = {}
    data = pe.data
    for off, value in pointers:
        rec = off - 8
        if rec < 0 or off + 12 > len(data):
            continue
        decoded, stored = struct.unpack_from("<II", data, rec)
        flags = struct.unpack_from("<I", data, off + 8)[0]
        if not (0 < decoded <= MAX_DECODED and 0 < stored <= decoded + 64 and flags < 8):
            continue
        doff = pe.va_to_off(value)
        va = pe.off_to_va(rec)
        if doff is None or va is None or doff + stored > len(data):
            continue
        records[va] = Storage(rec, va, decoded, stored, doff, flags)
    return records


def decode(pe: PeImage, record: Storage) -> Optional[bytes]:
    stored = pe.data[record.data_offset : record.data_offset + record.stored_size]
    if record.stored_size == record.decoded_size:
        return stored
    try:
        inflater = zlib.decompressobj(-15)
        out = inflater.decompress(stored, record.decoded_size + 1)
    except zlib.error:
        return None
    return out if len(out) == record.decoded_size else None


def find_groups(
    pe: PeImage, pointers: List[Tuple[int, int]], records: Dict[int, Storage]
) -> List[Dict[int, Storage]]:
    """Archive groups: u32 count, u32 0, count x {u32 tag, u32 0, u64 storage VA}."""
    entry_at = {off - 8: records[value] for off, value in pointers if value in records}
    groups: List[Dict[int, Storage]] = []
    data = pe.data
    for first in sorted(entry_at):
        head = first - 8
        if head < 0:
            continue
        count, pad = struct.unpack_from("<II", data, head)
        if pad or not 1 <= count <= 64:
            continue
        group: Dict[int, Storage] = {}
        for k in range(count):
            entry = first + 16 * k
            if entry not in entry_at:
                break
            tag, zero = struct.unpack_from("<II", data, entry)
            if zero or tag in group:
                break
            group[tag] = entry_at[entry]
        if len(group) == count:
            groups.append(group)
    return groups


class Selected(NamedTuple):
    role: Role
    stored: bytes
    record: Storage


def select(pe: PeImage, roles: Optional[Tuple[Role, ...]] = None) -> Tuple[List[Selected], List[str]]:
    roles = ROLES if roles is None else roles
    pointers = scan_pointers(pe)
    records = find_storage(pe, pointers)
    sizes = {role.decoded_size for role in roles}
    by_sha: Dict[str, List[Storage]] = {}
    decoded_sha: Dict[int, str] = {}
    for record in records.values():
        if record.decoded_size not in sizes:
            continue
        out = decode(pe, record)
        if out is None:
            continue
        digest = hashlib.sha256(out).hexdigest()
        decoded_sha[record.va] = digest
        by_sha.setdefault(digest, []).append(record)

    def stored_of(record: Storage) -> bytes:
        return pe.data[record.data_offset : record.data_offset + record.stored_size]

    def acceptable(role: Role, record: Storage) -> bool:
        if decoded_sha.get(record.va) != role.decoded_sha256:
            return False
        if (record.stored_size != record.decoded_size) != bool(role.flags & 1):
            return False
        if record.stored_size != role.stored_size:
            return False
        return role.stored_sha256 in (None, hashlib.sha256(stored_of(record)).hexdigest())

    bundles: Dict[int, List[Role]] = {}
    for role in roles:
        if role.bundle:
            bundles.setdefault(role.bundle, []).append(role)
    chosen: Dict[str, Storage] = {}
    groups = find_groups(pe, pointers, records)
    for members in bundles.values():
        want = {role.tag: role for role in members}
        for group in groups:
            if set(group) == set(want) and all(acceptable(want[t], group[t]) for t in want):
                for tag, role in want.items():
                    chosen[role.name] = group[tag]
                break
    for role in roles:
        if role.bundle == 0:
            match = next((r for r in by_sha.get(role.decoded_sha256, []) if acceptable(role, r)), None)
            if match is not None:
                chosen[role.name] = match
    missing = [role.name for role in roles if role.name not in chosen]
    selected = [Selected(role, stored_of(chosen[role.name]), chosen[role.name]) for role in roles if role.name in chosen]
    return selected, missing


def pack_container(source_sha256: bytes, selected: List[Selected]) -> bytes:
    """Identical layout to nvdriver tools/extract_gv100_firmware.py pack_container()."""
    header = PREFIX + RECORD * len(selected)
    payload = bytearray()
    table = bytearray()
    for item in selected:
        while (header + len(payload)) % 8:
            payload.append(0)
        offset = header + len(payload)
        payload += item.stored
        role = item.role
        table += struct.pack(
            "<8I", role.descriptor, role.bundle, role.tag, role.decoded_size,
            len(item.stored), role.flags, offset, 0,
        )
        table += hashlib.sha256(item.stored).digest()
    return MAGIC + struct.pack("<II", VERSION, len(selected)) + source_sha256 + bytes(table) + bytes(payload)


def system_root() -> str:
    """The active Windows directory (%SystemRoot%), for the default paths."""
    for name in ("SystemRoot", "SYSTEMROOT", "windir"):
        value = os.environ.get(name)
        if value:
            return value
    raise SystemExit(
        "SystemRoot is not set, so there is no default Windows directory.\n"
        "Pass --sys PATH (or --driver-store DIR) and --out PATH."
    )


def default_out() -> Path:
    return Path(os.path.join(system_root(), "System32", "drivers", OUT_NAME))


def driver_store_glob() -> str:
    return os.path.join(system_root(), "System32", "DriverStore", "FileRepository", DRIVER_STORE_PACKAGES)


class Source(NamedTuple):
    path: Path
    data: bytes
    selected: List[Selected]
    missing: List[str]


def load_source(path: Path, roles: Optional[Tuple[Role, ...]] = None) -> Source:
    """Read and select one driver. Read and PE-format failures become SystemExit, which
    discovery treats as "skip this package" and an explicit --sys/--driver-store reports."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise SystemExit(f"{path}: cannot read ({error.strerror or error})")
    try:
        pe = PeImage(data)
    except ValueError as error:
        raise SystemExit(f"{path}: {error}")
    selected, missing = select(pe, roles)
    return Source(path, data, selected, missing)


def locate_sys(
    sys_path: Optional[str], driver_store: Optional[str], roles: Optional[Tuple[Role, ...]] = None
) -> Source:
    """Explicit --sys / --driver-store are used as given; otherwise search the DriverStore."""
    if sys_path:
        path = Path(sys_path)
        if not path.is_file():
            raise SystemExit(f"nvlddmkm.sys not found: {path}")
        return load_source(path, roles)
    if driver_store:
        path = Path(driver_store) / "nvlddmkm.sys"
        if not path.is_file():
            raise SystemExit(f"nvlddmkm.sys not found: {path}")
        return load_source(path, roles)
    pattern = driver_store_glob()
    dirs = sorted(d for d in glob.glob(pattern) if os.path.isdir(d))
    candidates = [Path(d) / "nvlddmkm.sys" for d in dirs if (Path(d) / "nvlddmkm.sys").is_file()]
    if not candidates:
        raise SystemExit(
            f"No nvlddmkm.sys found in the Windows DriverStore ({pattern}).\n"
            "Install the stock NVIDIA R580 driver or pass --sys PATH."
        )
    return discover(candidates, roles)


def discover(candidates: List[Path], roles: Optional[Tuple[Role, ...]] = None) -> Source:
    """Newest-sorted DriverStore candidate that carries every role.

    If none does, the newest-sorted readable candidate is returned so the caller
    reports its missing roles.
    """
    if len(candidates) > 1:
        print("Several DriverStore packages found; checking each for the required roles:", file=sys.stderr)
    fallback: Optional[Source] = None
    for path in reversed(candidates):
        try:
            source = load_source(path, roles)
        except SystemExit as error:
            print(f"  {path}: skipped ({error})", file=sys.stderr)
            continue
        if len(candidates) > 1:
            status = "all roles" if not source.missing else f"{len(source.missing)} roles missing"
            print(f"  {path}: {status}", file=sys.stderr)
        if not source.missing:
            return source
        if fallback is None:
            fallback = source
    if fallback is None:
        raise SystemExit("No DriverStore nvlddmkm.sys could be read as a PE32+ image; pass --sys PATH.")
    return fallback


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sys", help="path to an R580 nvlddmkm.sys (default: search the DriverStore)")
    src.add_argument("--driver-store", help="DriverStore nv_dispi.inf_amd64_* folder to read nvlddmkm.sys from")
    ap.add_argument("--chip", choices=tuple(CHIP_LABEL), default="gp102", help="GPU to stage for (default: gp102)")
    ap.add_argument("--out", help=f"container path (default: %%SystemRoot%%\\System32\\drivers\\{OUT_NAME})")
    ap.add_argument("--dry-run", action="store_true", help="select and report, but write nothing")
    args = ap.parse_args(argv)

    roles = chip_roles(args.chip)
    label = CHIP_LABEL[args.chip]
    # --dry-run writes nothing, so it needs no output path (and no SystemRoot off Windows).
    out: Optional[Path] = Path(args.out) if args.out else (None if args.dry_run else default_out())
    sys_path, data, selected, missing = locate_sys(args.sys, args.driver_store, roles)
    if out is not None and out.exists() and out.resolve() == sys_path.resolve():
        raise SystemExit("--out must not replace the source driver")
    digest = hashlib.sha256(data).digest()
    print(f"Source: {sys_path} ({len(data)} bytes, SHA-256 {digest.hex()})")
    known = KNOWN_SOURCES.get(digest.hex())
    print(f"Source build: {known}" if known else "Source build: not in the verified list; selecting by digest")
    if missing:
        print(f"error: {len(missing)} of {len(roles)} {label} firmware roles are not in this driver:", file=sys.stderr)
        for name in missing:
            role = next(r for r in roles if r.name == name)
            print(f"  {name:<26} {role.pack:<14} {role.decoded_size:>7} B  sha256 {role.decoded_sha256[:16]}", file=sys.stderr)
        print(f"This driver build does not carry the R580 images the {label} path was verified with.", file=sys.stderr)
        return 1
    for item in selected:
        role = item.role
        print(f"  {role.name:<26} desc {role.descriptor:#x} tag {role.tag:#04x} "
              f"{role.decoded_size:>7} B (stored {len(item.stored):>6}) @ file {item.record.offset:#x}")
    blob = pack_container(digest, selected)
    print(f"Container: {len(selected)} records, {len(blob)} bytes, SHA-256 {hashlib.sha256(blob).hexdigest()}")
    if args.dry_run or out is None:
        return 0
    write_atomic(out, blob)
    print(f"Staged {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
