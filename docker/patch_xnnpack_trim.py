#!/usr/bin/env python3
"""
Trim XNNPACK to what the shipped models use (WebAssembly build only).

XNNPACK selects its code at run time: every operator constructor (xnn_create_*) switches over
all data types and every kernel table (xnn_init_*_config) references the microkernels of its
type, so the linker keeps the kernels of every operator/type combination that xnnrt's subgraph
calls can reach, whether a model uses it or not (uint8, fp16, NCHW/sparse, dynamically
quantized 4-bit, unused unary/binary operators, the generic "reference" kernels ...).

This script keeps an allowlist and turns everything else into a stub:

  KEEP_OPERATORS  operator constructors of src/operators/*.c that stay as they are. Every other
                  one returns xnn_status_unsupported_hardware, the status XNNPACK itself uses
                  for "no kernels for this in this build": xnn_create_runtime() fails and
                  xnnrt::Interpreter::create() reports it (loadSegmentationModel returns -3,
                  "preparing the model failed").
  KEEP_OPERATOR_STEPS  the xnn_reshape_* / xnn_setup_* functions of the kept operators; the
                  others (and xnn_run_*) return the same status.
  KEEP_CONFIGS    kernel tables (src/configs/*.c, src/pack-lh.cc) that stay as they are. Every
                  other one returns NULL when all the kept code that can still ask for it
                  handles NULL as "unsupported" (NULL_SAFE_CALLERS), otherwise it traps
                  (__builtin_trap: a WebAssembly "unreachable" error in the JavaScript caller).
  REFERENCE       the generic C++ reference kernels (src/reference/*.cc): only the
                  instantiations listed here remain; any other combination returns NULL
                  (-> xnn_status_unsupported_parameter).

What a kept function calls in its own source file is kept too (the trace does not see a
function inlined into its caller); the set is checked (EXPECTED_SAME_FILE_CALLEES).

So a model that needs something outside the lists fails loudly when it is loaded; it never
computes with a different kernel. The lists are the functions that run when the models of
package/models (2 corner models, 4 orientation models) and the synthetic models that
tools/verify/paths.cjs runs (tools/verify/fixtures/models) are loaded and run in the three variants (tools/verify/xnn-trace, which also
checks these lists: `check-trim.py`), i.e. whole constructors and whole kernel tables: the
choice of a microkernel inside a kept table (x86/ARM tuned variants, rows per call) and of a
compute function depends on the host and on the thread count and is never trimmed.

After adding or changing a model: tools/verify/xnn-trace/README.md.

Fails if the source is not the expected one (a name of the lists is missing, the number of
constructors or tables differs, a reference function has another body), so a change of
XNNPACK can never skip or misapply the patch silently.

Usage: patch_xnnpack_trim.py <xnnpack_directory>
       patch_xnnpack_trim.py --lists        (print the lists as JSON, for check-trim.py)
"""
import glob
import json
import os
import re
import sys

# Operator constructors that run with the shipped models (xnn-trace). 17 of 120.
KEEP_OPERATORS = """
xnn_create_binary_elementwise_nd
xnn_create_constant_pad_nd_x32
xnn_create_convolution2d_nhwc_f32
xnn_create_convolution2d_nhwc_f32_f16
xnn_create_convolution2d_nhwc_qs8_qc8w
xnn_create_copy_nc_x32
xnn_create_copy_nc_x8
xnn_create_fully_connected_nc_f32
xnn_create_fully_connected_nc_f32_f16
xnn_create_fully_connected_nc_qd8_f32_qc8w
xnn_create_fully_connected_nc_qs8
xnn_create_fully_connected_nc_qs8_qc8w
xnn_create_reduce_nd
xnn_create_resize_bilinear2d_nhwc
xnn_create_softmax_nc_f32
xnn_create_transpose_nd_x32
xnn_create_unary_elementwise_nc
""".split()

# The reshape and setup functions of those operators (same source files; xnn-trace). 30 of 227
# xnn_reshape_* / xnn_setup_* / xnn_run_*. The others can only be called on an operator whose
# constructor is excluded and return xnn_status_unsupported_hardware too.
KEEP_OPERATOR_STEPS = """
xnn_reshape_binary_elementwise_nd
xnn_reshape_constant_pad_nd_x32
xnn_reshape_convolution2d_nhwc_f32
xnn_reshape_convolution2d_nhwc_qs8_qc8w
xnn_reshape_copy_nc_x32
xnn_reshape_copy_nc_x8
xnn_reshape_fully_connected_nc_f32
xnn_reshape_fully_connected_nc_qd8_f32_qc8w
xnn_reshape_fully_connected_nc_qs8
xnn_reshape_fully_connected_nc_qs8_qc8w
xnn_reshape_reduce_nd
xnn_reshape_resize_bilinear2d_nhwc
xnn_reshape_softmax_nc_f32
xnn_reshape_transpose_nd_x32
xnn_reshape_unary_elementwise_nc
xnn_setup_binary_elementwise_nd
xnn_setup_constant_pad_nd_x32
xnn_setup_convolution2d_nhwc_f32
xnn_setup_convolution2d_nhwc_qs8_qc8w
xnn_setup_copy_nc_x32
xnn_setup_copy_nc_x8
xnn_setup_fully_connected_nc_f32
xnn_setup_fully_connected_nc_qd8_f32_qc8w
xnn_setup_fully_connected_nc_qs8
xnn_setup_fully_connected_nc_qs8_qc8w
xnn_setup_reduce_nd
xnn_setup_resize_bilinear2d_nhwc
xnn_setup_softmax_nc_f32
xnn_setup_transpose_nd_x32
xnn_setup_unary_elementwise_nc
""".split()

# Kernel tables (src/configs/*.c, src/pack-lh.cc) whose getter runs with the shipped models
# (xnn-trace). 33 of 174.
# Some are only probed (the caller asks whether a better kernel exists and gets a table without
# WebAssembly kernels): xnn_init_pf32_gemm_config, xnn_init_pqs8_qc8w_gemm_config,
# xnn_init_qp8_f32_qc8w_gemm_config, xnn_init_qdu8_f32_qc8w_gemm_config.
KEEP_CONFIGS = """
xnn_init_hardware_config
xnn_init_f32_clamp_config
xnn_init_f32_dwconv_config
xnn_init_f32_gemm_config
xnn_init_f32_gemm_nr2_config
xnn_init_f32_igemm_config
xnn_init_f32_qdint8_pack_lh_config
xnn_init_f32_raddstoreexpminusmax_config
xnn_init_f32_rmax_config
xnn_init_f32_rminmax_config
xnn_init_f32_rsum_config
xnn_init_f32_sigmoid_config
xnn_init_f32_to_qs8_cvt_config
xnn_init_f32_vadd_config
xnn_init_f32_vmul_config
xnn_init_f32_vmulcaddc_config
xnn_init_pf32_gemm_config
xnn_init_pqs8_qc8w_gemm_config
xnn_init_qd8_f32_qc8w_gemm_config
xnn_init_qdu8_f32_qc8w_gemm_config
xnn_init_qp8_f32_qc8w_gemm_config
xnn_init_qs8_cvt_config
xnn_init_qs8_qc8w_dwconv_config
xnn_init_qs8_qc8w_gemm_config
xnn_init_qs8_rsum_config
xnn_init_qs8_vadd_config
xnn_init_qs8_vmul_config
xnn_init_s8_ibilinear_config
xnn_init_transpose_config
xnn_init_x8_lut_config
xnn_init_xx_copy_config
xnn_init_xx_fill_config
xnn_init_xx_pad_config
""".split()

# Functions of kept code that ask for a kernel table and treat NULL as "unsupported" (read on
# XNNPACK 585e73e6): the table selection of the generic unary, binary, reduce and resize
# operators (-> xnn_status_unsupported_parameter / _hardware when the runtime is created) and
# the two subgraph optimizations that probe for a better GEMM kernel. An excluded table returns
# NULL if every call to its getter outside the excluded constructors is in one of these
# functions (92 tables: e.g. float TANH, uint8 ADD, REDUCE_MIN). The other excluded tables trap:
# they are only referenced by excluded constructors or by code that runs for an operator type
# that can no longer be created (49 tables: e.g. the packed-LHS tables in reshape_*).
NULL_SAFE_CALLERS = [
    ("src/operators/unary-elementwise-nc.c", "get_config"),
    ("src/operators/binary-elementwise-nd.c", "init_config"),
    ("src/operators/reduce-nd.c", "xnn_create_reduce_nd"),
    ("src/operators/resize-bilinear-nhwc.c", "get_ibilinear_nhwc_config"),
    ("src/subgraph.c", "convert_gemm_to_qduint8"),
    ("src/subgraph.c", "xnn_subgraph_optimize_packed_lhs"),
]

# Totals of the pinned XNNPACK: a different number means new or removed functions -> review.
EXPECTED_OPERATORS = 120
EXPECTED_SAME_FILE_CALLEES = []
EXPECTED_OPERATOR_STEPS = 227
EXPECTED_CONFIGS = 174
EXPECTED_NULL_CONFIGS = 92

STUB_MARK = "// excluded: docker/patch_xnnpack_trim.py"
OPERATOR_STUB = f"  return xnn_status_unsupported_hardware;  {STUB_MARK}\n"
NULL_STUB = f"  return NULL;  {STUB_MARK}\n"
TRAP_STUB = f"  __builtin_trap();  {STUB_MARK}\n"

# Reference kernels: (file, exact original function, replacement).
UNARY_REFERENCE_OLD = """const xnn_unary_elementwise_config* xnn_init_unary_reference_config(
    xnn_unary_operator op, xnn_datatype input_datatype,
    xnn_datatype output_datatype) {
  if (op == xnn_unary_convert) {
    return get_convert_config(input_datatype, output_datatype);
  } else if (input_datatype == output_datatype) {
    return get_config(op, input_datatype);
  } else {
    return nullptr;
  }
}
"""
# Kept: int8 LOGISTIC (builds the lookup table), the int32 -> int8 conversion at the end of an
# int8 MEAN (synthetic int8 models of tools/verify/fixtures).
UNARY_REFERENCE_NEW = """const xnn_unary_elementwise_config* xnn_init_unary_reference_config(
    xnn_unary_operator op, xnn_datatype input_datatype,
    xnn_datatype output_datatype) {
  // Only the reference kernels the shipped models use: docker/patch_xnnpack_trim.py
  if (op == xnn_unary_sigmoid && input_datatype == xnn_datatype_qint8 &&
      output_datatype == xnn_datatype_qint8) {
    return get_config<SigmoidOp<float>>(xnnpack::quantized<int8_t>());
  }
  if (op == xnn_unary_convert && input_datatype == xnn_datatype_int32 &&
      output_datatype == xnn_datatype_qint8) {
    return get_convert_config(int32_t(), xnnpack::quantized<int8_t>());
  }
  return nullptr;
}
"""
# The same two kernels, as xnn-trace names them (for check-trim.py).
REFERENCE_KEPT = {
    "sigmoid qint8->qint8": "unary_ukernel_quantized<xnnpack::quantized<signed char, void>, "
                            "xnnpack::quantized<signed char, void>, (anonymous namespace)::SigmoidOp<float>>",
    "convert int32->qint8": "unary_ukernel_quantized_output<int, xnnpack::quantized<signed char, void>, "
                            "(anonymous namespace)::ConvertOp<int, float>>",
}
BINARY_REFERENCE_OLD = """const struct xnn_binary_elementwise_config* xnn_init_binary_reference_config(
    enum xnn_binary_operator type, enum xnn_datatype datatype) {
  switch (type) {
"""
BINARY_REFERENCE_NEW = """const struct xnn_binary_elementwise_config* xnn_init_binary_reference_config(
    enum xnn_binary_operator type, enum xnn_datatype datatype) {
  return nullptr;  // no reference binary kernel is used: docker/patch_xnnpack_trim.py
  switch (type) {
"""


def fail(message):
    sys.exit(f"patch_xnnpack_trim: {message}")


def stub_functions(path, pattern, keep, stub_for):
    """Insert a stub as first statement of every function matching `pattern` (group 1: its
    name) that is not in `keep`. Returns the names found."""
    with open(path) as f:
        src = f.read()
    out, pos, names = [], 0, []
    for m in re.finditer(pattern, src, re.M):
        name = m.group(1)
        brace = src.find("{", m.end())
        semicolon = src.find(";", m.end())
        if brace < 0 or (0 <= semicolon < brace):
            continue  # a declaration
        if src[brace + 1] != "\n":
            fail(f"unexpected layout of {name} in {path}")
        names.append(name)
        if name in keep:
            continue
        out.append(src[pos:brace + 2])
        out.append(stub_for(name))
        pos = brace + 2
    out.append(src[pos:])
    with open(path, "w") as f:
        f.write("".join(out))
    return names


def same_file_callees(paths, pattern, keep):
    """Names matching `pattern` (group 1) that a function staying in the build calls in its own
    source file, transitively: a kept function, or a static helper, can have such a callee
    inlined, and then the trace only shows the caller. They are kept too."""
    definition = re.compile(r"^(?:static |inline |XNN_\w+ )*(?:const )?(?:enum |struct |union )?[\w*]+[\s*]+(\w+)\(", re.M)
    extra = set()
    for path in paths:
        with open(path) as f:
            src = f.read()
        public = set(re.findall(pattern, src, re.M))
        starts = [(m.start(), m.group(1)) for m in definition.finditer(src)]
        bodies = {}
        for i, (pos, name) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(src)
            bodies[name] = bodies.get(name, "") + src[pos:end]
        changed = True
        while changed:
            changed = False
            for name, body in bodies.items():
                if name in public and name not in keep and name not in extra:
                    continue  # will be a stub: its calls do not count
                for callee in set(re.findall(r"\b(xnn_\w+)\(", body)) & public:
                    if callee != name and callee not in keep and callee not in extra:
                        extra.add(callee)
                        changed = True
    return extra


def getter_callers(root, keep):
    """{getter: {(file, function), ...}} for the calls to kernel table getters that are not in
    `keep`, outside the functions already stubbed (run after the constructors are stubbed)."""
    callers = {}
    files = []
    for pattern in ("src/*.c", "src/*.cc", "src/operators/*.c", "src/subgraph/*.c", "src/reference/*.cc"):
        files += glob.glob(os.path.join(root, pattern))
    definition = re.compile(r"^(?:static |inline |XNN_\w+ )*(?:const )?(?:enum |struct |union )?[\w*]+[\s*]+(\w+)\(")
    for path in sorted(files):
        function, stubbed = None, False
        with open(path) as f:
            for line in f:
                m = definition.match(line)
                if m and not line.rstrip().endswith(";"):
                    function, stubbed = m.group(1), False
                if STUB_MARK in line:
                    stubbed = True
                if stubbed:
                    continue
                for getter in re.findall(r"\b(xnn_init_\w+_config)\(", line):
                    if getter not in keep and getter != function:
                        callers.setdefault(getter, set()).add((os.path.relpath(path, root), function))
    return callers


def replace_once(path, old, new):
    with open(path) as f:
        src = f.read()
    if src.count(old) != 1:
        fail(f"expected source not found in {path}:\n{old}")
    with open(path, "w") as f:
        f.write(src.replace(old, new))


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--lists":
        json.dump({"operators": KEEP_OPERATORS, "operator_steps": KEEP_OPERATOR_STEPS, "configs": KEEP_CONFIGS,
                   "reference": REFERENCE_KEPT},
                  sys.stdout, indent=1)
        return
    if len(sys.argv) != 2:
        sys.exit("usage: patch_xnnpack_trim.py <xnnpack_directory> | --lists")
    root = sys.argv[1]
    for name, items in (("KEEP_OPERATORS", KEEP_OPERATORS), ("KEEP_OPERATOR_STEPS", KEEP_OPERATOR_STEPS),
                        ("KEEP_CONFIGS", KEEP_CONFIGS)):
        if len(set(items)) != len(items):
            fail(f"duplicate names in {name}")

    for path in glob.glob(os.path.join(root, "src", "**", "*.c*"), recursive=True):
        with open(path) as f:
            if STUB_MARK in f.read():
                fail(f"{path} is already patched")

    operator_files = sorted(glob.glob(os.path.join(root, "src", "operators", "*.c")))
    config_files = sorted(glob.glob(os.path.join(root, "src", "configs", "*.c"))) + [os.path.join(root, "src", "pack-lh.cc")]
    operator_pattern = r"^(?:XNN_\w+ )*enum xnn_status (xnn_(?:create|reshape|setup|run)_\w+)\("
    config_pattern = r"^(?:XNN_\w+ )*const (?:struct )?\w+\* (xnn_init_\w+_config)\("
    # The trace does not see a function inlined into its caller: what a kept function calls in
    # its own file is kept as well.
    inlined_operators = same_file_callees(operator_files, operator_pattern, set(KEEP_OPERATORS) | set(KEEP_OPERATOR_STEPS))
    inlined_configs = same_file_callees(config_files, config_pattern, set(KEEP_CONFIGS))
    for name in sorted(inlined_operators | inlined_configs):
        print(f"  kept as a same-file callee of a kept function: {name}")
    if sorted(inlined_operators | inlined_configs) != sorted(EXPECTED_SAME_FILE_CALLEES):
        fail("the same-file callees of the kept functions are not the expected ones "
             f"({sorted(EXPECTED_SAME_FILE_CALLEES)}): XNNPACK changed, review the lists")

    operators, steps = [], []
    for path in operator_files:
        operators += stub_functions(path, r"^(?:XNN_\w+ )*enum xnn_status (xnn_create_\w+)\(",
                                    set(KEEP_OPERATORS) | inlined_operators, lambda name: OPERATOR_STUB)
        steps += stub_functions(path, r"^(?:XNN_\w+ )*enum xnn_status (xnn_(?:reshape|setup|run)_\w+)\(",
                                set(KEEP_OPERATOR_STEPS) | inlined_operators, lambda name: OPERATOR_STUB)

    # Excluded kernel tables: NULL where every remaining caller handles it, a trap elsewhere.
    kept_configs = set(KEEP_CONFIGS) | inlined_configs
    callers = getter_callers(root, kept_configs | {"xnn_init_unary_reference_config",
                                                   "xnn_init_binary_reference_config"})
    safe = set(NULL_SAFE_CALLERS)
    missing = sorted(c for c in safe if not any(c in sites for sites in callers.values()))
    if missing:
        fail(f"NULL_SAFE_CALLERS not found in the source: {missing}")
    null_configs = {getter for getter, sites in callers.items() if sites <= safe}
    configs = []
    for path in config_files:
        configs += stub_functions(path, config_pattern, kept_configs,
                                  lambda name: NULL_STUB if name in null_configs else TRAP_STUB)

    for label, found, keep, expected in (("operator constructors", operators, KEEP_OPERATORS, EXPECTED_OPERATORS),
                                         ("operator reshape/setup/run functions", steps, KEEP_OPERATOR_STEPS,
                                          EXPECTED_OPERATOR_STEPS),
                                         ("kernel tables", configs, KEEP_CONFIGS, EXPECTED_CONFIGS)):
        if len(set(found)) != len(found):
            fail(f"{label} defined twice: {sorted(n for n in set(found) if found.count(n) > 1)}")
        missing = sorted(set(keep) - set(found))
        if missing:
            fail(f"{label} of the lists not found in the source: {missing}")
        if len(found) != expected:
            fail(f"{len(found)} {label} found, {expected} expected: XNNPACK changed, review the lists")
    if not null_configs <= set(configs) or len(null_configs) != EXPECTED_NULL_CONFIGS:
        fail(f"{len(null_configs)} excluded kernel tables are only reached from NULL_SAFE_CALLERS, "
             f"{EXPECTED_NULL_CONFIGS} expected: XNNPACK changed, read the callers again")
    kept = lambda found, names: sum(1 for n in found if n in names)
    kept_operators = kept(operators, set(KEEP_OPERATORS) | inlined_operators)
    kept_steps = kept(steps, set(KEEP_OPERATOR_STEPS) | inlined_operators)
    print(f"  operator constructors: {kept_operators} kept, {len(operators) - kept_operators} "
          "return xnn_status_unsupported_hardware")
    print(f"  operator reshape/setup/run functions: {kept_steps} kept, "
          f"{len(steps) - kept_steps} return xnn_status_unsupported_hardware")
    print(f"  kernel tables: {len(kept_configs)} kept, {len(null_configs)} return NULL, "
          f"{len(configs) - len(kept_configs) - len(null_configs)} trap")

    replace_once(os.path.join(root, "src", "reference", "unary-elementwise.cc"),
                 UNARY_REFERENCE_OLD, UNARY_REFERENCE_NEW)
    replace_once(os.path.join(root, "src", "reference", "binary-elementwise.cc"),
                 BINARY_REFERENCE_OLD, BINARY_REFERENCE_NEW)
    print(f"  reference kernels: {', '.join(REFERENCE_KEPT)}; no binary one")
    print("=== XNNPACK trimmed to the shipped models ===")


if __name__ == "__main__":
    main()
