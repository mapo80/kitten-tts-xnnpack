#!/usr/bin/env python3
"""
Comprehensive XNNPACK patcher for Emscripten/WebAssembly support.
Patches CMakeLists.txt and all cmake/*.cmake files to disable x86/ARM microkernels.

This script ensures that XNNPACK compiles correctly for WebAssembly by:
1. Adding Emscripten detection FIRST in target processor detection
2. Adding wasm32 to valid processor list
3. Wrapping x86/ARM-specific cmake files with Emscripten guards
4. Clearing x86/ARM microkernel source lists for Emscripten builds
"""
import sys
import os
import re
import glob

if len(sys.argv) < 2:
    print("Usage: patch_xnnpack.py <xnnpack_directory>")
    sys.exit(1)

xnnpack_dir = sys.argv[1]
cmake_main = os.path.join(xnnpack_dir, "CMakeLists.txt")
cmake_dir = os.path.join(xnnpack_dir, "cmake")

print(f"=== Patching XNNPACK in {xnnpack_dir} ===\n")

# ============ PATCH 1: Main CMakeLists.txt ============
print("Step 1: Patching main CMakeLists.txt...")

with open(cmake_main, 'r') as f:
    content = f.read()

# Add Emscripten to supported systems regex (old pipe-style format)
content = re.sub(
    r'\(Darwin\|Linux\|Android\|Windows\|CYGWIN\|MSYS\|QURT\)',
    r'(Darwin|Linux|Android|Windows|CYGWIN|MSYS|QURT|Emscripten)',
    content
)

# Add Emscripten to supported systems regex (new CMake MATCHES format at line ~331)
# Original: "^(Android|Darwin|iOS|Linux|Windows|CYGWIN|MSYS|QURT)$"
content = re.sub(
    r'"\^\(Android\|Darwin\|iOS\|Linux\|Windows\|CYGWIN\|MSYS\|QURT\)\$"',
    r'"^(Android|Darwin|iOS|Linux|Windows|CYGWIN|MSYS|QURT|Emscripten)$"',
    content
)

# PATCH 1a: Force WASM target processor when building for Emscripten
# This is needed because CMAKE_SYSTEM_NAME might not be properly propagated to subprojects
# We inject this at the very beginning of target processor detection
emscripten_processor_check = '''# --- [ WASM build forced via patch - skip all other processor detection
# When XNNPACK_TARGET_PROCESSOR is passed from parent cmake (TFLite), use it
IF(XNNPACK_TARGET_PROCESSOR MATCHES "^wasm")
  MESSAGE(STATUS "=== WASM TARGET PROCESSOR ALREADY SET: ${XNNPACK_TARGET_PROCESSOR} ===")
ELSEIF(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  MESSAGE(STATUS "=== EMSCRIPTEN DETECTED - Setting target processor to wasm ===")
  SET(XNNPACK_TARGET_PROCESSOR "wasm")
ELS'''

# Replace the "# --- [ Determine target processor" line and the following IF(EMSCRIPTEN) block
# First, try to match if there's already an IF(EMSCRIPTEN) block
content = re.sub(
    r'(# --- \[ Determine target processor\s*\n)(IF\(EMSCRIPTEN\))',
    emscripten_processor_check + r'E\2',
    content
)
# If no IF(EMSCRIPTEN), try IF(CMAKE_OSX_ARCHITECTURES)
content = re.sub(
    r'(# --- \[ Determine target processor\s*\n)(IF\(CMAKE_OSX_ARCHITECTURES\))',
    emscripten_processor_check + r'E\2',
    content
)

# PATCH 1b: Add wasm32 to the valid processor regex check
# Original: "^(x86(_64)?|arm64|riscv(32|64|128)|Hexagon|ppc64)$"
content = re.sub(
    r'MATCHES "\^\(x86\(_64\)\?',
    r'MATCHES "^(wasm32|x86(_64)?',
    content
)

# PATCH 1c: Add comprehensive Emscripten options block after PROJECT()
emscripten_block = '''
# ============ EMSCRIPTEN/WASM COMPREHENSIVE OPTIONS ============
IF(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  MESSAGE(STATUS "=== EMSCRIPTEN: Configuring WASM-only build options ===")

  # Disable ALL x86 microkernel options
  SET(XNNPACK_ENABLE_ASSEMBLY OFF CACHE BOOL "Disable assembly" FORCE)
  SET(XNNPACK_ENABLE_JIT OFF CACHE BOOL "Disable JIT" FORCE)
  SET(XNNPACK_ENABLE_MEMOPT OFF CACHE BOOL "Disable memopt" FORCE)
  SET(XNNPACK_ENABLE_SPARSE ON CACHE BOOL "Enable sparse" FORCE)

  # Disable x86 ISA extensions
  SET(XNNPACK_ENABLE_AVX OFF CACHE BOOL "Disable AVX" FORCE)
  SET(XNNPACK_ENABLE_AVX2 OFF CACHE BOOL "Disable AVX2" FORCE)
  SET(XNNPACK_ENABLE_AVX512F OFF CACHE BOOL "Disable AVX512F" FORCE)
  SET(XNNPACK_ENABLE_AVX512SKX OFF CACHE BOOL "Disable AVX512SKX" FORCE)
  SET(XNNPACK_ENABLE_AVX256SKX OFF CACHE BOOL "Disable AVX256SKX" FORCE)
  SET(XNNPACK_ENABLE_AVX256VNNI OFF CACHE BOOL "Disable AVX256VNNI" FORCE)
  SET(XNNPACK_ENABLE_AVX256VNNIGFNI OFF CACHE BOOL "Disable AVX256VNNIGFNI" FORCE)
  SET(XNNPACK_ENABLE_AVX512AMX OFF CACHE BOOL "Disable AVX512AMX" FORCE)
  SET(XNNPACK_ENABLE_AVX512FP16 OFF CACHE BOOL "Disable AVX512FP16" FORCE)
  SET(XNNPACK_ENABLE_AVX512VNNIGFNI OFF CACHE BOOL "Disable AVX512VNNIGFNI" FORCE)
  SET(XNNPACK_ENABLE_AVXVNNI OFF CACHE BOOL "Disable AVXVNNI" FORCE)
  SET(XNNPACK_ENABLE_AVXVNNIINT8 OFF CACHE BOOL "Disable AVXVNNIINT8" FORCE)
  SET(XNNPACK_ENABLE_FMA3 OFF CACHE BOOL "Disable FMA3" FORCE)
  SET(XNNPACK_ENABLE_F16C OFF CACHE BOOL "Disable F16C" FORCE)
  SET(XNNPACK_ENABLE_SSE OFF CACHE BOOL "Disable SSE" FORCE)
  SET(XNNPACK_ENABLE_SSE2 OFF CACHE BOOL "Disable SSE2" FORCE)
  SET(XNNPACK_ENABLE_SSE3 OFF CACHE BOOL "Disable SSE3" FORCE)
  SET(XNNPACK_ENABLE_SSSE3 OFF CACHE BOOL "Disable SSSE3" FORCE)
  SET(XNNPACK_ENABLE_SSE41 OFF CACHE BOOL "Disable SSE41" FORCE)
  SET(XNNPACK_ENABLE_SSE42 OFF CACHE BOOL "Disable SSE42" FORCE)
  SET(XNNPACK_ENABLE_XOP OFF CACHE BOOL "Disable XOP" FORCE)

  # Disable ARM ISA extensions
  SET(XNNPACK_ENABLE_ARM_FP16_SCALAR OFF CACHE BOOL "Disable ARM FP16" FORCE)
  SET(XNNPACK_ENABLE_ARM_FP16_VECTOR OFF CACHE BOOL "Disable ARM FP16 vector" FORCE)
  SET(XNNPACK_ENABLE_ARM_BF16 OFF CACHE BOOL "Disable ARM BF16" FORCE)
  SET(XNNPACK_ENABLE_ARM_DOTPROD OFF CACHE BOOL "Disable ARM DOTPROD" FORCE)
  SET(XNNPACK_ENABLE_ARM_I8MM OFF CACHE BOOL "Disable ARM I8MM" FORCE)
  SET(XNNPACK_ENABLE_ARM_SME OFF CACHE BOOL "Disable ARM SME" FORCE)
  SET(XNNPACK_ENABLE_ARM_SME2 OFF CACHE BOOL "Disable ARM SME2" FORCE)

  # Disable other architectures
  SET(XNNPACK_ENABLE_VSX OFF CACHE BOOL "Disable VSX" FORCE)
  SET(XNNPACK_ENABLE_HVX OFF CACHE BOOL "Disable HVX" FORCE)
  SET(XNNPACK_ENABLE_RISCV_VECTOR OFF CACHE BOOL "Disable RISC-V Vector" FORCE)

  # WASM SIMD is controlled by parent cmake via XNNPACK_ENABLE_WASM_SIMD
  # Keep Relaxed SIMD enabled for conv/dwconv coverage on WASM.
  SET(XNNPACK_ENABLE_WASM_RELAXED_SIMD ON CACHE BOOL "Enable WASM Relaxed SIMD" FORCE)

  MESSAGE(STATUS "=== XNNPACK options configured for WASM-only ===")
ENDIF()
# =============================================================

'''

if 'EMSCRIPTEN: Configuring WASM-only build options' not in content:
    # Insert after PROJECT() declaration
    content = re.sub(
        r'(PROJECT\(XNNPACK[^)]*\)[^\n]*\n)',
        r'\1' + emscripten_block,
        content,
        count=1
    )
    print("  ✓ Added Emscripten options block to CMakeLists.txt")
else:
    print("  ℹ Emscripten options block already present")

with open(cmake_main, 'w') as f:
    f.write(content)

# ============ PATCH 2: Wrap x86/ARM-specific cmake files ============
print("\nStep 2: Wrapping x86/ARM-specific cmake files...")

# Patterns that indicate x86 or ARM specific code (NOT WASM SIMD!)
x86_arm_flag_patterns = [
    '-mfma', '-mf16c', '-mavx', '-msse', '-mavx2', '-mavx512',
    '-mfpu=neon', '-march=armv', '-mfp16'
]

# WASM SIMD patterns - files with these should NOT be wrapped
wasm_simd_patterns = ['-msimd128', 'wasmsimd', 'wasm_simd', 'WASM_SIMD']

cmake_files = glob.glob(os.path.join(cmake_dir, "**", "*.cmake"), recursive=True)
patched_count = 0

for cmake_file in cmake_files:
    with open(cmake_file, 'r') as f:
        file_content = f.read()

    # Check if this file has x86/ARM compiler flags
    has_arch_flags = any(flag in file_content for flag in x86_arm_flag_patterns)

    # Check if this file has WASM SIMD patterns - DO NOT WRAP these!
    has_wasm_simd = any(pattern in file_content for pattern in wasm_simd_patterns)

    if has_arch_flags and not has_wasm_simd and 'IF(NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")' not in file_content:
        # Wrap entire file in Emscripten guard
        guarded_content = '''# Emscripten guard - skip x86/ARM-specific configurations
IF(NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")

''' + file_content + '''

ENDIF() # End Emscripten guard
'''
        with open(cmake_file, 'w') as f:
            f.write(guarded_content)

        filename = os.path.relpath(cmake_file, xnnpack_dir)
        print(f"  ✓ Wrapped {filename}")
        patched_count += 1

if patched_count == 0:
    print("  ℹ No x86/ARM-specific cmake files found (or already patched)")
else:
    print(f"  ✓ Patched {patched_count} cmake files")

# ============ PATCH 3: Clear x86/ARM microkernel source lists ============
print("\nStep 3: Clearing x86/ARM microkernel source lists...")

# Find microkernels cmake file
microkernel_files = [
    os.path.join(cmake_dir, "microkernels", "prod_microkernels.cmake"),
    os.path.join(cmake_dir, "microkernels.cmake"),
]

microkernel_file = None
for mf in microkernel_files:
    if os.path.exists(mf):
        microkernel_file = mf
        break

if microkernel_file:
    with open(microkernel_file, 'r') as f:
        mk_content = f.read()

    if 'Emscripten x86/ARM microkernel exclusion' not in mk_content:
        exclusion_block = '''
# Emscripten x86/ARM microkernel exclusion - clear non-WASM source lists
IF(CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  MESSAGE(STATUS "=== CLEARING x86/ARM microkernel sources for Emscripten ===")

  # Clear x86 ISA-specific microkernel source lists
  SET(PROD_FMA3_MICROKERNEL_SRCS "")
  SET(PROD_AVX_MICROKERNEL_SRCS "")
  SET(PROD_AVX2_MICROKERNEL_SRCS "")
  SET(PROD_AVX512_MICROKERNEL_SRCS "")
  SET(PROD_AVX512F_MICROKERNEL_SRCS "")
  SET(PROD_AVX512SKX_MICROKERNEL_SRCS "")
  SET(PROD_AVX512VBMI_MICROKERNEL_SRCS "")
  SET(PROD_AVX512VNNI_MICROKERNEL_SRCS "")
  SET(PROD_AVX512FP16_MICROKERNEL_SRCS "")
  SET(PROD_F16C_MICROKERNEL_SRCS "")
  SET(PROD_SSE_MICROKERNEL_SRCS "")
  SET(PROD_SSE2_MICROKERNEL_SRCS "")
  SET(PROD_SSE41_MICROKERNEL_SRCS "")
  SET(PROD_SSE42_MICROKERNEL_SRCS "")
  SET(PROD_SSSE3_MICROKERNEL_SRCS "")
  SET(PROD_XOP_MICROKERNEL_SRCS "")
  SET(PROD_AVX256SKX_MICROKERNEL_SRCS "")
  SET(PROD_AVX256VNNI_MICROKERNEL_SRCS "")
  SET(PROD_AVX256VNNIGFNI_MICROKERNEL_SRCS "")
  SET(PROD_AVX512AMX_MICROKERNEL_SRCS "")
  SET(PROD_AVX512VNNIGFNI_MICROKERNEL_SRCS "")
  SET(PROD_AVXVNNI_MICROKERNEL_SRCS "")
  SET(PROD_AVXVNNIINT8_MICROKERNEL_SRCS "")

  # Clear ARM ISA-specific microkernel source lists
  SET(PROD_NEON_MICROKERNEL_SRCS "")
  SET(PROD_NEONFP16_MICROKERNEL_SRCS "")
  SET(PROD_NEONFP16ARITH_MICROKERNEL_SRCS "")
  SET(PROD_NEONDOT_MICROKERNEL_SRCS "")
  SET(PROD_NEONBF16_MICROKERNEL_SRCS "")
  SET(PROD_NEONI8MM_MICROKERNEL_SRCS "")
  SET(PROD_NEONFMA_MICROKERNEL_SRCS "")
  SET(PROD_AARCH32_MICROKERNEL_SRCS "")
  SET(PROD_AARCH64_MICROKERNEL_SRCS "")

  MESSAGE(STATUS "=== x86/ARM microkernel sources cleared ===")
ENDIF()

'''
        # Prepend to start of file
        mk_content = exclusion_block + mk_content

        with open(microkernel_file, 'w') as f:
            f.write(mk_content)

        filename = os.path.relpath(microkernel_file, xnnpack_dir)
        print(f"  ✓ Added microkernel exclusion to {filename}")
    else:
        print("  ℹ Microkernel exclusion already present")
else:
    print("  ⚠ Microkernel cmake file not found (this may be OK)")

# ============ PATCH 4: Patch microkernel library definitions ============
print("\nStep 4: Patching microkernel library definitions...")

# Find all cmake files that define microkernel libraries with arch-specific flags
microkernel_cmake_dir = os.path.join(cmake_dir, "microkernels")
if os.path.exists(microkernel_cmake_dir):
    mk_cmake_files = glob.glob(os.path.join(microkernel_cmake_dir, "*.cmake"))

    for mk_file in mk_cmake_files:
        with open(mk_file, 'r') as f:
            mk_content = f.read()

        # Check for arch-specific library definitions with compiler flags
        # But NOT if it contains WASM SIMD patterns
        has_wasm_simd = any(pattern in mk_content for pattern in wasm_simd_patterns)
        if 'TARGET_COMPILE_OPTIONS' in mk_content and any(flag in mk_content for flag in x86_arm_flag_patterns) and not has_wasm_simd:
            if 'Emscripten arch guard' not in mk_content:
                # Wrap entire file
                guarded = '''# Emscripten arch guard - skip arch-specific microkernel definitions
IF(NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")

''' + mk_content + '''

ENDIF() # End Emscripten arch guard
'''
                with open(mk_file, 'w') as f:
                    f.write(guarded)
                filename = os.path.relpath(mk_file, xnnpack_dir)
                print(f"  ✓ Wrapped microkernel file: {filename}")
else:
    print("  ℹ No microkernels cmake directory found")

# ============ PATCH 5: ADD WASM SIMD microkernels to PROD_MICROKERNEL_SRCS ============
print("\nStep 5: Adding WASM SIMD microkernels to build...")

# The critical issue: XNNPACK's CMakeLists.txt has no condition to include WASM SIMD microkernels
# We need to add one after the existing architecture conditions (after line ~706)

with open(cmake_main, 'r') as f:
    content = f.read()

# Look for where architecture-specific microkernels end and add WASM support
# The pattern is: after all the IF(XNNPACK_TARGET_PROCESSOR...) blocks for riscv

wasm_microkernel_block = '''
# --- WASM microkernel support (added by patch) ---
IF(XNNPACK_TARGET_PROCESSOR MATCHES "^wasm")
  # Always add scalar WASM microkernels (no SIMD required)
  LIST(APPEND PROD_MICROKERNEL_SRCS ${PROD_WASM_MICROKERNEL_SRCS})
  LIST(APPEND NON_PROD_MICROKERNEL_SRCS ${NON_PROD_WASM_MICROKERNEL_SRCS})
  MESSAGE(STATUS "=== WASM scalar microkernels added ===")

  # Only add WASM SIMD microkernels if SIMD is enabled
  IF(XNNPACK_ENABLE_WASM_SIMD)
    MESSAGE(STATUS "=== ADDING WASM SIMD MICROKERNELS (SIMD enabled) ===")
    MESSAGE(STATUS "PROD_WASMSIMD_MICROKERNEL_SRCS count: ${PROD_WASMSIMD_MICROKERNEL_SRCS}")
    LIST(APPEND PROD_MICROKERNEL_SRCS ${PROD_WASMSIMD_MICROKERNEL_SRCS})
    LIST(APPEND NON_PROD_MICROKERNEL_SRCS ${NON_PROD_WASMSIMD_MICROKERNEL_SRCS})
    MESSAGE(STATUS "=== WASM SIMD MICROKERNELS ADDED ===")
  ELSE()
    MESSAGE(STATUS "=== WASM SIMD disabled - using scalar microkernels only ===")
  ENDIF()
ENDIF()
# --- End WASM microkernel support ---

'''

# Check if we already added this
if 'WASM microkernel support (added by patch)' not in content:
    # Find the end of the riscv block which is the last architecture block
    # Pattern: ENDIF() after the riscv block, before SET(ALL_MICROKERNEL_SRCS
    pattern = r'(IF\(XNNPACK_TARGET_PROCESSOR MATCHES "\^riscv"\).*?ENDIF\(\))\s*\n(\s*SET\(ALL_MICROKERNEL_SRCS)'

    match = re.search(pattern, content, re.DOTALL)
    if match:
        # Insert WASM block between riscv block and SET(ALL_MICROKERNEL_SRCS
        content = content[:match.end(1)] + '\n' + wasm_microkernel_block + match.group(2) + content[match.end(2):]
        print("  ✓ Added WASM SIMD microkernel block after riscv block")
    else:
        # Try alternative: find SET(ALL_MICROKERNEL_SRCS and insert before it
        pattern2 = r'\nSET\(ALL_MICROKERNEL_SRCS \$\{PROD_MICROKERNEL_SRCS\}'
        if re.search(pattern2, content):
            content = re.sub(
                pattern2,
                wasm_microkernel_block + 'SET(ALL_MICROKERNEL_SRCS ${PROD_MICROKERNEL_SRCS}',
                content,
                count=1
            )
            print("  ✓ Added WASM SIMD microkernel block before ALL_MICROKERNEL_SRCS")
        else:
            print("  ⚠ Could not find insertion point for WASM SIMD microkernels")
else:
    print("  ℹ WASM SIMD microkernel block already present")

with open(cmake_main, 'w') as f:
    f.write(content)

# ============ PATCH 6: Add WASM SIMD compiler flags ============
print("\nStep 6: Adding WASM SIMD compiler flags...")

# XNNPACK needs -msimd128 for WASM SIMD sources but doesn't have it
# We need to add SET_PROPERTY for WASMSIMD sources similar to how NEON sources get -mfpu=neon

with open(cmake_main, 'r') as f:
    content = f.read()

wasm_compile_flags_block = '''
# --- WASM SIMD compile flags (added by patch) ---
IF(XNNPACK_TARGET_PROCESSOR MATCHES "^wasm" AND XNNPACK_ENABLE_WASM_SIMD)
  MESSAGE(STATUS "=== SETTING WASM SIMD COMPILE FLAGS ===")
  # Enable WASM SIMD 128-bit for all WASMSIMD microkernels
  SET_PROPERTY(SOURCE ${ALL_WASMSIMD_MICROKERNEL_SRCS} APPEND_STRING PROPERTY COMPILE_FLAGS " -msimd128 ")
  SET_PROPERTY(SOURCE ${ALL_WASMRELAXEDSIMD_MICROKERNEL_SRCS} APPEND_STRING PROPERTY COMPILE_FLAGS " -msimd128 -mrelaxed-simd ")
  MESSAGE(STATUS "=== WASM SIMD COMPILE FLAGS SET ===")
ELSEIF(XNNPACK_TARGET_PROCESSOR MATCHES "^wasm")
  MESSAGE(STATUS "=== WASM SIMD disabled - skipping SIMD compile flags ===")
ENDIF()
# --- End WASM SIMD compile flags ---

'''

if 'SETTING WASM SIMD COMPILE FLAGS' not in content:
    # Find where compile flags are set - look for SET_PROPERTY(SOURCE.*COMPILE_FLAGS
    # Insert at the end of the compile flags section, before the main library definitions
    # Pattern: after the last IF(XNNPACK_TARGET_PROCESSOR ...) block with SET_PROPERTY

    # Find the end of the x86 compile flags block
    pattern = r'(IF\(XNNPACK_TARGET_PROCESSOR MATCHES "\^x86\(_64\)\?\$"\)\s*\n.*?ENDIF\(\))'
    match = re.search(pattern, content, re.DOTALL)
    if match:
        insert_pos = match.end()
        content = content[:insert_pos] + '\n' + wasm_compile_flags_block + content[insert_pos:]
        print("  ✓ Added WASM SIMD compile flags after x86 block")
    else:
        # Alternative: find after all SET_PROPERTY blocks
        # Look for ADD_LIBRARY(microkernels-all or similar
        pattern2 = r'(ADD_LIBRARY\(microkernels-all)'
        match2 = re.search(pattern2, content)
        if match2:
            content = content[:match2.start()] + wasm_compile_flags_block + content[match2.start():]
            print("  ✓ Added WASM SIMD compile flags before microkernels-all library")
        else:
            print("  ⚠ Could not find insertion point for WASM compile flags")
else:
    print("  ℹ WASM SIMD compile flags already present")

with open(cmake_main, 'w') as f:
    f.write(content)

# ============ Verification ============
print("\n=== Verification ===")
print(f"Checking for Emscripten mentions in patched files:\n")

# Check main file
with open(cmake_main, 'r') as f:
    main_content = f.read()
emscripten_count = main_content.count('Emscripten')
print(f"  CMakeLists.txt: {emscripten_count} mentions of 'Emscripten'")

# Check if wasm32 is in the processor check
if 'wasm32' in main_content:
    print("  CMakeLists.txt: ✓ wasm32 processor support added")
else:
    print("  CMakeLists.txt: ⚠ wasm32 processor support may be missing")

# Check patched cmake files
for f in glob.glob(os.path.join(cmake_dir, "**", "*.cmake"), recursive=True):
    with open(f, 'r') as file:
        if 'Emscripten' in file.read():
            filename = os.path.relpath(f, xnnpack_dir)
            print(f"  {filename}: ✓ Emscripten guard present")

print("\n=== Patch complete! ===")
