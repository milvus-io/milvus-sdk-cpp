#!/usr/bin/env bash

# Licensed to the LF AI & Data foundation under one
# or more contributor license agreements. See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership. The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

BUILD_OUTPUT_DIR="cmake_build"
BUILD_TYPE="Debug"
UNIT_TEST="OFF"
SYS_TEST="OFF"
BUILD_TEST="OFF"
MAKE_CLEAN="OFF"
RUN_FORMAT="ON"
RUN_CPPLINT="OFF"
BUILD_COVERAGE="OFF"
MILVUS_SDK_VERSION=${MILVUS_SDK_VERSION:-}
DO_INSTALL="OFF"
CMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX:-/usr/local}
BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS:-ON}
UNITY=${UNITY:-OFF}
LINE=${LINE:-OFF}
MILVUS_UNITY_BATCH_SIZE=${MILVUS_UNITY_BATCH_SIZE:-8}
BUILD_FROM_CONAN="ON"
CPPSTD=${CPPSTD:-14}
# Extra flags appended verbatim to the `conan install` command (e.g.
# "-s compiler=gcc -s compiler.version=13 -s compiler.libcxx=libstdc++11" to
# build with a compiler other than the detected default). Word-split with quote
# handling (see CONAN_EXTRA_ARGS below), so callers may embed quotes (e.g. for
# -c tools.build:exelinkflags='["-Wl,..."]').
CONAN_EXTRA=${CONAN_EXTRA:-}
# One custom Conan profile applied to both the host and build profiles
# (-pr:h/-pr:b), e.g. a profile that pins a specific compiler and, via
# [conf] tools.build:compiler_executables, the actual compiler binaries.
# Kept separate from CONAN_EXTRA so the two never clobber each other;
# command-line -s settings in CONAN_EXTRA still override profile settings.
CONAN_PROFILE=${CONAN_PROFILE:-}
if [[ ! "${CPPSTD}" =~ ^[0-9]+$ ]]; then
  echo "ERROR! CPPSTD must be a numeric C++ standard value, such as 14, 17, or 20"
  exit 1
fi
case "${UNITY}" in
  ON|OFF) ;;
  *)
    echo "ERROR! UNITY must be ON or OFF"
    exit 1
    ;;
esac
case "${LINE}" in
  ON|OFF) ;;
  *)
    echo "ERROR! LINE must be ON or OFF"
    exit 1
    ;;
esac
if ! [[ "${MILVUS_UNITY_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR! MILVUS_UNITY_BATCH_SIZE must be a positive integer"
  exit 1
fi
if [[ "${LINE}" == "ON" ]]; then
  MILVUS_DEBUG_INFO="line-tables"
else
  MILVUS_DEBUG_INFO="full"
fi

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 3)}"
if [ ${JOBS} -lt 3 ] ; then
    JOBS=3
fi
if [ ${JOBS} -gt 10 ] ; then
    JOBS=10
fi

while getopts "t:v:ulrcsphizf" arg; do
  case $arg in
  t)
    BUILD_TYPE=$OPTARG # BUILD_TYPE
    ;;
  v)
    MILVUS_SDK_VERSION=$OPTARG
    ;;
  l)
    RUN_CPPLINT="ON"
    BUILD_TEST="ON"  # lint requires build with ut
    ;;
  r)
    if [[ -d ${BUILD_OUTPUT_DIR} ]]; then
      rm -rf ./${BUILD_OUTPUT_DIR}
      MAKE_CLEAN="ON"
    fi
    ;;
  u)
    UNIT_TEST="ON"
    BUILD_TEST="ON"
    ;;
  c)
    BUILD_COVERAGE="ON"
    ;;
  s)
    SYS_TEST="ON"
    BUILD_TEST="ON"
    ;;
  p)
    BUILD_TYPE=RelWithDebInfo
    RUN_CPPLINT="OFF"
    SYS_TEST="OFF"
    UNIT_TEST="OFF"
    BUILD_TEST="OFF"
    MAKE_CLEAN="ON"
    ;;
  i)
    DO_INSTALL="ON"
    ;;
  z)
    BUILD_FROM_CONAN="OFF"
    ;;
  f)
    # Disable in-place clang-format of source files. Used by reproducible
    # builds (e.g. the package / release target) that must not mutate the
    # working tree.
    RUN_FORMAT="OFF"
    ;;
  h) # help
    echo "

parameter:
-t: build type(default: Debug)
-v: sdk version override(default: latest git tag from CMake)
-l: run cpplint, clang-format and clang-tidy(default: OFF)
-u: build with unit testing(default: OFF)
-r: clean before build
-s: build with system testing(default: OFF)
-c: build with coverage
-p: build with production(-t RelWithDebInfo -r)
-i: do install
-z: build without conan-managed dependencies
-f: skip in-place clang-format of source files (for reproducible builds)
-h: help

usage:
./build.sh -t \${BUILD_TYPE} -v \${MILVUS_SDK_VERSION} [-l] [-r] [-r] [-s] [-p] [-h]"
    exit 0
    ;;
  ?)
    echo "ERROR! unknown argument"
    exit 1
    ;;
  esac
done

if [[ "${UNITY}" == "ON" && "${BUILD_COVERAGE}" == "ON" ]]; then
  echo "WARNING: UNITY=ON with coverage can distort lcov per-file line attribution (lines may be credited to the generated unity batch files). Keeping UNITY=OFF for coverage runs is recommended."
fi

if [[ ! -d ${BUILD_OUTPUT_DIR} ]]; then
  mkdir ${BUILD_OUTPUT_DIR}
fi

cd ${BUILD_OUTPUT_DIR}

# remove make cache since build.sh -l use default variables
# force update the variables each time
make rebuild_cache >/dev/null 2>&1

if [[ "${BUILD_FROM_CONAN}" == "ON" ]]; then
  echo "Use Conan-managed dependencies"
  # Conan 2 integration (Conan-only dependency management).
  # Dependencies must come from Conan; external gRPC is not supported.
  # Users can override the Conan executable via CONAN.
  CONAN=${CONAN:-conan}
  CONAN_LIBCXX_SETTINGS=()
  if [[ -n "${CONAN_LIBCXX:-}" ]]; then
    CONAN_LIBCXX_SETTINGS+=("-s" "compiler.libcxx=${CONAN_LIBCXX}")
  fi
  # Host profile uses CPPSTD (default 14) — applies to everything linked into
  # libmilvus_sdk.so, so the ABI matches the SDK's own compilation.
  #
  # Build profile uses a newer C++ standard for build-time tools only
  # (protoc, grpc_cpp_plugin, cmake, and their transitive deps). Recent
  # versions of these tools pull in a newer abseil that ConanCenter only
  # publishes with a higher cppstd; requesting a lower one triggers
  # "compatible packages" fallback and protobuf's cppstd-match validation
  # then rejects the combination. Setting the build profile to the cppstd
  # ConanCenter actually publishes makes Conan hit the cache directly.
  #
  # This is purely a build-time concern — nothing from the build profile
  # ends up in libmilvus_sdk.so, so it doesn't affect the SDK's ABI or
  # what C++ standard consumers need.
  BUILD_CPPSTD=17

  # Conan install generates a toolchain and CMake dependency config files.
  ${CONAN} --version || exit 1

  if [[ "${BUILD_TEST}" == "ON" ]]; then
    CONAN_WITH_TESTS=True
  else
    CONAN_WITH_TESTS=False
  fi

  # Build folder layout follows Conan 2 CMakeToolchain defaults:
  #   cmake_build/build/<BuildType>/generators/conan_toolchain.cmake
  # Workaround: CMake 4.x removed compat with cmake_minimum_required < 3.5,
  # which breaks older Conan recipes (e.g. c-ares/1.19.1).
  export CMAKE_POLICY_VERSION_MINIMUM=3.5

  # Parse CONAN_EXTRA as the shell would (word-split while honoring embedded
  # quotes), so it behaves like flags typed directly on the conan command line.
  # Use shlex rather than eval: malformed quoting or command substitution can
  # never execute or be silently dropped, and any parse error fails the build.
  CONAN_EXTRA_ARGS=()
  if [[ -n "${CONAN_EXTRA}" ]]; then
    _conan_extra_tmp="$(mktemp)"
    if ! python3 - "${CONAN_EXTRA}" > "${_conan_extra_tmp}" <<'PY'
import shlex, sys
try:
    args = shlex.split(sys.argv[1])
except ValueError as exc:
    sys.stderr.write(f"CONAN_EXTRA parse error: {exc}\n")
    sys.exit(1)
if args:
    sys.stdout.write("\0".join(args) + "\0")
PY
    then
      rm -f "${_conan_extra_tmp}"
      echo "ERROR! CONAN_EXTRA could not be parsed: ${CONAN_EXTRA}"
      exit 1
    fi
    # mapfile -d requires bash 4.4, but macOS ships /bin/bash 3.2.57; use a
    # bash-3.2-compatible NUL-delimited reader so a parse failure is never
    # silently swallowed.
    while IFS= read -r -d '' _conan_extra_arg; do
      CONAN_EXTRA_ARGS+=("${_conan_extra_arg}")
    done < "${_conan_extra_tmp}"
    rm -f "${_conan_extra_tmp}"
  fi

  # Apply one custom profile to both the host and build contexts.
  CONAN_PROFILE_ARGS=()
  if [[ -n "${CONAN_PROFILE}" ]]; then
    CONAN_PROFILE_ARGS=("-pr:h" "${CONAN_PROFILE}" "-pr:b" "${CONAN_PROFILE}")
  fi

  ${CONAN} install .. \
    -of . \
    -s build_type=${BUILD_TYPE} \
    -s compiler.cppstd=${CPPSTD} \
    "${CONAN_LIBCXX_SETTINGS[@]}" \
    -s:b build_type=${BUILD_TYPE} \
    -s:b compiler.cppstd=${BUILD_CPPSTD} \
    -o "&:with_tests=${CONAN_WITH_TESTS}" \
    -c tools.build:jobs=${JOBS} \
    --build=missing \
    "${CONAN_PROFILE_ARGS[@]}" \
    "${CONAN_EXTRA_ARGS[@]}" || exit 1

  TOOLCHAIN_FILE="${PWD}/build/${BUILD_TYPE}/generators/conan_toolchain.cmake"
  if [ ! -f "${TOOLCHAIN_FILE}" ]; then
    echo "ERROR! Conan toolchain not found at ${TOOLCHAIN_FILE}"
    echo "Make sure Conan 2 is installed and 'conan install' finished successfully."
    exit 1
  fi

else
  if [ -z "$GRPC_PATH" ]; then
    echo "Use internal gRPC package"
  else
    echo "External gRPC path: ${GRPC_PATH}"
    # set GRPC_PATH into path environment since the build process will call protoc to compile milvus porot files
    # and the protoc executable requires some libraries under the gRPC install path
    unameOut="$(uname -s)"
    case "${unameOut}" in
        Linux*)
          export LD_LIBRARY_PATH="${GRPC_PATH}/lib:${LD_LIBRARY_PATH}"
          ;;
        Darwin*)
          export DYLD_LIBRARY_PATH="${GRPC_PATH}/lib:${DYLD_LIBRARY_PATH}"
          ;;
        MINGW*)
          export LD_LIBRARY_PATH="${GRPC_PATH}/lib;${LD_LIBRARY_PATH}"
          ;;
        *)
          echo "gRPC path is not passed into environment path"
    esac
  fi
fi

CMAKE_VERSION_ARG=""
if [[ -n "${MILVUS_SDK_VERSION}" ]]; then
  CMAKE_VERSION_ARG="-DMILVUS_SDK_VERSION=${MILVUS_SDK_VERSION}"
fi

if [ -z "${CMAKE_BUILD_EXAMPLES}" ]; then
    # Examples are excluded from coverage reports anyway (scripts/coverage.sh filters
    # "*/examples/*"), so skip compiling and linking 60+ instrumented binaries for
    # coverage runs unless explicitly requested.
    if [[ "${BUILD_COVERAGE}" == "ON" ]]; then
        CMAKE_BUILD_EXAMPLES="OFF"
    else
        CMAKE_BUILD_EXAMPLES="ON"
    fi
fi
case "${CMAKE_BUILD_EXAMPLES}" in
  ON|OFF)
    ;;
  *)
    echo "ERROR! CMAKE_BUILD_EXAMPLES must be ON or OFF"
    exit 1
    ;;
esac

MILVUS_ENABLE_PCH=ON
if [[ "${RUN_CPPLINT}" == "ON" ]]; then
  # clang-tidy is installed as a Clang binary and cannot read a PCH generated by GCC.
  MILVUS_ENABLE_PCH=OFF
  # Unity batches replace per-file entries in compile_commands.json, which breaks
  # clang-tidy's per-source lookups; lint trees must stay one file per TU.
  if [[ "${UNITY}" == "ON" ]]; then
    echo "NOTE: lint build forces UNITY=OFF so clang-tidy sees per-file compile commands."
    UNITY=OFF
  fi
fi

CMAKE_CMD="cmake \
-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN_FILE} \
-DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
-DCMAKE_CXX_STANDARD=${CPPSTD} \
-DMILVUS_BUILD_TEST=${BUILD_TEST} \
-DMILVUS_BUILD_COVERAGE=${BUILD_COVERAGE} \
-DMILVUS_BUILD_EXAMPLES=${CMAKE_BUILD_EXAMPLES} \
-DMILVUS_ENABLE_PCH=${MILVUS_ENABLE_PCH} \
${CMAKE_VERSION_ARG} \
-DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX} \
-DBUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} \
-DMILVUS_ENABLE_UNITY=${UNITY} \
-DMILVUS_UNITY_BATCH_SIZE=${MILVUS_UNITY_BATCH_SIZE} \
-DMILVUS_DEBUG_INFO=${MILVUS_DEBUG_INFO} \
-DGRPC_PATH=${GRPC_PATH} \
-DBUILD_FROM_CONAN=${BUILD_FROM_CONAN} \
../"
echo ${CMAKE_CMD}
${CMAKE_CMD} || exit 1

# if centos 7, enable devtoolset-7
if [ -f /opt/rh/devtoolset-7/enable ] ; then
  source /opt/rh/devtoolset-7/enable
fi

if [[ ${MAKE_CLEAN} == "ON" ]]; then
  make clean
fi

if [[ ${RUN_FORMAT} == "ON" ]]; then
  find ../src/include/milvus ../src/impl ../test ../examples ../tutorial \
    \( -iname '*.h' -o -iname '*.cpp' -o -iname '*.hpp' \) -print0 | xargs -0 make clang-format -i
fi

if [[ ${RUN_CPPLINT} == "ON" ]]; then
  # cpplint check
  make lint
  if [ $? -ne 0 ]; then
    echo "ERROR! cpplint check failed"
    exit 1
  fi
  echo "cpplint check passed!"

  # clang-format check
  make check-clang-format
  if [ $? -ne 0 ]; then
    echo "ERROR! clang-format check failed"
    exit 1
  fi
  echo "clang-format check passed!"

  # clang-tidy check
  make -j ${JOBS} || exit 1
  make check-clang-tidy
  if [ $? -ne 0 ]; then
    echo "ERROR! clang-tidy check failed"
    exit 1
  fi
  echo "clang-tidy check passed!"
else
  # compile and build
  make -j ${JOBS}  || exit 1
fi

if [[ "${UNIT_TEST}" == "ON" ]]; then
  make -j ${JOBS}  || exit 1
  # Suppress gRPC verbose logs during tests
  GRPC_VERBOSITY=ERROR ./test/testing-ut || exit 1
  GRPC_VERBOSITY=ERROR ./test/testing-it || exit 1
fi

if [[ "${SYS_TEST}" == "ON" ]]; then
  make -j ${JOBS}  || exit 1
  # Suppress gRPC verbose logs during tests
  GRPC_VERBOSITY=ERROR ./test/testing-st || exit 1
fi

if [[ "${DO_INSTALL}" == "ON" ]]; then
  make install || exit 1
fi
