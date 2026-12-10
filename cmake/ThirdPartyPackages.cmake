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

include_guard(GLOBAL)

include(FetchContent)

# The superbuild tracks the same dependency versions as the Conan path
# (conanfile.py: grpc/1.69.0, abseil/20250127.0).
#
# Why grpc is bumped to 1.69.0: abseil/20240116.2 does not compile with
# newer toolchains (e.g. gcc-16) because absl/container/internal/
# container_memory.h uses uintptr_t without including <cstdint>, so abseil
# must move to 20250127.0. grpc/1.65.0's published ConanCenter recipe pins
# abseil to [>=20240116.1 <20240117.0], which excludes 20250127.0, so grpc
# must move alongside. grpc/1.69.0 is the last grpc that stays on C++14
# (grpc >= 1.70 requires C++17), keeping the SDK's deliberate C++14 ABI.
#
# Why zlib/abseil are overridden here: grpc 1.69.0 still vendors a broken
# zlib 1.3 (its zutil.h defines fdopen(fd,mode) NULL under TARGET_OS_MAC,
# which clashes with the macOS SDK's <stdio.h> and does not compile on
# macOS) and a broken abseil (2024-08, missing the <cstdint> include that
# container_memory.h needs on newer compilers). gRPC's module providers
# honor ZLIB_ROOT_DIR / ABSL_ROOT_DIR, so this superbuild FetchContent's
# zlib 1.3.1 and abseil 20250127.0 and feeds them to grpc instead of the
# vendored copies. Both fixes are upstream (zlib 1.3.1, abseil 20250127.0);
# none of these are milvus-sdk-cpp issues.
set(GRPC_VERSION 1.69.0)
set(GOOGLETEST_VERSION 1.12.1)
set(ZLIB_VERSION 1.3.1)
set(ABSEIL_VERSION 20250127.0)
Set(FETCHCONTENT_QUIET FALSE)

set(GRPC_SRC_URL https://github.com/grpc/grpc.git)
set(GTEST_SRC_URL https://github.com/google/googletest.git)
set(ZLIB_SRC_URL https://github.com/madler/zlib.git)
set(ABSEIL_SRC_URL https://github.com/abseil/abseil-cpp.git)

# grpc
FetchContent_Declare(
    grpc
    GIT_REPOSITORY    ${GRPC_SRC_URL}
    GIT_TAG           v${GRPC_VERSION}
    GIT_SHALLOW       TRUE
    GIT_PROGRESS      TRUE
)

# googletest
FetchContent_Declare(
    googletest
    GIT_REPOSITORY    ${GTEST_SRC_URL}
    GIT_TAG           release-${GOOGLETEST_VERSION}
    GIT_SHALLOW       TRUE
    GIT_PROGRESS      TRUE
)

# Fixed replacements for gRPC's vendored zlib/abseil (see the note above).
FetchContent_Declare(
    zlib_override
    GIT_REPOSITORY    ${ZLIB_SRC_URL}
    GIT_TAG           v${ZLIB_VERSION}
    GIT_SHALLOW       TRUE
    GIT_PROGRESS      TRUE
)
FetchContent_Declare(
    abseil_override
    GIT_REPOSITORY    ${ABSEIL_SRC_URL}
    GIT_TAG           ${ABSEIL_VERSION}
    GIT_SHALLOW       TRUE
    GIT_PROGRESS      TRUE
)

# grpc
if ("${MILVUS_WITH_GRPC}" STREQUAL "package")
    message(STATUS "Finding gRPC lib from specified path: ${GRPC_PATH}")
    find_package(absl
        CONFIG
        HINTS ${GRPC_PATH}
        REQUIRED)
    find_package(Protobuf
        CONFIG
        HINTS ${GRPC_PATH}
        REQUIRED)
    find_package(gRPC
        CONFIG
        HINTS ${GRPC_PATH}
        REQUIRED)
    set(protobuf_SOURCE_DIR ${GRPC_PATH}/include)
else ()
    if (WIN32)
        set(OPENSSL_NO_ASM_TXT "YES")
    else ()
        set(OPENSSL_NO_ASM_TXT "NO")
    endif ()
    if (NOT grpc_POPULATED)
        message(STATUS "Downloading gRPC source code from: ${GRPC_SRC_URL}")
        FetchContent_Populate(grpc)
        if (WIN32)
            set(OPENSSL_NO_ASM YES  CACHE INTERNAL "")
        endif()
        set(gRPC_SSL_PROVIDER "module" CACHE INTERNAL "")
        set(gRPC_PROTOBUF_PROVIDER "module" CACHE INTERNAL "")
        set(gRPC_BUILD_TESTS OFF CACHE INTERNAL "")
        set(gRPC_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
        set(RE2_BUILD_TESTING OFF CACHE INTERNAL "")
    # Avoid install/export from gRPC's vendored protobuf/utf8_range in this superbuild.
    # CMake export sets in protobuf can fail when its Abseil deps aren't part of the same export.
    set(protobuf_INSTALL OFF CACHE INTERNAL "")
    set(utf8_range_ENABLE_INSTALL OFF CACHE INTERNAL "")
        # We're not installing/exporting abseil from this superbuild; keep it in-tree.
        # Enabling install can cause CMake export-set errors when gRPC's abseil targets
        # depend on googletest/gmock targets that aren't part of the export.
        set(ABSL_ENABLE_INSTALL OFF CACHE INTERNAL "")
        set(ABSL_PROPAGATE_CXX_STD ON CACHE INTERNAL "")
        # Point gRPC's module providers at the fixed zlib/abseil sources so
        # add_subdirectory(gRPC) builds those instead of the vendored copies.
        FetchContent_Populate(zlib_override)
        FetchContent_Populate(abseil_override)
        set(ZLIB_ROOT_DIR "${zlib_override_SOURCE_DIR}" CACHE INTERNAL "")
        set(ABSL_ROOT_DIR "${abseil_override_SOURCE_DIR}" CACHE INTERNAL "")
        set(_MILVUS_BUILD_SHARED_LIBS "${BUILD_SHARED_LIBS}")
        set(BUILD_SHARED_LIBS OFF)
        add_subdirectory(${grpc_SOURCE_DIR} ${grpc_BINARY_DIR} EXCLUDE_FROM_ALL)
        set(BUILD_SHARED_LIBS "${_MILVUS_BUILD_SHARED_LIBS}")
        unset(_MILVUS_BUILD_SHARED_LIBS)
        set(protobuf_SOURCE_DIR ${grpc_SOURCE_DIR}/third_party/protobuf/src)
        add_library(gRPC::grpc++ ALIAS grpc++)
        add_executable(gRPC::grpc_cpp_plugin ALIAS grpc_cpp_plugin)
    endif ()
endif ()

# googletest
if ("${MILVUS_WITH_GTEST}" STREQUAL "package")
    # In Conan/package builds, GTest is expected to be provided by the toolchain (CMakeDeps).
    find_package(GTest CONFIG REQUIRED)
else()
    if (NOT googletest_POPULATED)
        message(STATUS "Downloading googletest source code from: ${GTEST_SRC_URL}")
        FetchContent_Populate(googletest)
        # Disable install to keep the build self-contained.
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(_MILVUS_BUILD_SHARED_LIBS "${BUILD_SHARED_LIBS}")
        set(BUILD_SHARED_LIBS OFF)
        add_subdirectory(${googletest_SOURCE_DIR} ${googletest_BINARY_DIR} EXCLUDE_FROM_ALL)
        set(BUILD_SHARED_LIBS "${_MILVUS_BUILD_SHARED_LIBS}")
        unset(_MILVUS_BUILD_SHARED_LIBS)
    endif()

    # Normalize target names for consumers.
    if (TARGET gtest AND NOT TARGET GTest::gtest)
        add_library(GTest::gtest ALIAS gtest)
    endif()
    if (TARGET gtest_main AND NOT TARGET GTest::gtest_main)
        add_library(GTest::gtest_main ALIAS gtest_main)
    endif()
    if (TARGET gmock AND NOT TARGET GTest::gmock)
        add_library(GTest::gmock ALIAS gmock)
    endif()
    if (TARGET gmock_main AND NOT TARGET GTest::gmock_main)
        add_library(GTest::gmock_main ALIAS gmock_main)
    endif()
endif()
