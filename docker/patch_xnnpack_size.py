#!/usr/bin/env python3
"""
Size patches for XNNPACK in the WebAssembly build.

On WebAssembly XNNPACK registers scalar fallback kernels for fp16 SIN and COS
(xnn_f16_vsin / xnn_f16_vcos, ~83 KB of WASM together). They are only used by
fp16 graphs containing SIN/COS: our models have no such ops and fp16 compute is
not enabled on WebAssembly anyway. Under Emscripten the configs are left empty,
so creating such an operator reports "unsupported" instead.

Fails if the expected source is not found (e.g. after an XNNPACK update), so a
patch can never be skipped silently.

Usage: patch_xnnpack_size.py <xnnpack_directory>
"""
import os
import sys

if len(sys.argv) != 2:
    sys.exit("usage: patch_xnnpack_size.py <xnnpack_directory>")

path = os.path.join(sys.argv[1], "src", "configs", "unary-elementwise-config.c")
with open(path) as f:
    src = f.read()

for config, kernel in [
    ("f16_cosine_config", "xnn_f16_vcos_ukernel__scalar_rational_3_2_div_u4"),
    ("f16_sine_config", "xnn_f16_vsin_ukernel__scalar_rational_3_2_div_u4"),
]:
    old = f"#else\n  {config}.ukernel = XNN_INIT_UNARY_UKERNEL({kernel});\n#endif"
    new = f"#elif !defined(__EMSCRIPTEN__)\n  {config}.ukernel = XNN_INIT_UNARY_UKERNEL({kernel});\n#endif"
    if src.count(old) != 1:
        sys.exit(f"patch_xnnpack_size: expected fallback for {config} not found in {path}")
    src = src.replace(old, new)
    print(f"  {config}: scalar fallback disabled under Emscripten")

with open(path, "w") as f:
    f.write(src)
print("=== XNNPACK size patches applied ===")
