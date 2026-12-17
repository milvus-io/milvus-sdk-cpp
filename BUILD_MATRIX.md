# Build Matrix

Compiler-toolchain validation matrix for the milvus-sdk-cpp, validated via the `try-build` GitHub Actions workflow
(`.github/workflows/try-build.yaml`) plus the regular CI matrix (`main.yaml`). Builds use grpc/1.69.0 +
abseil/20250127.0; the no-conan (FetchContent superbuild) path additionally overrides gRPC's vendored zlib with
1.3.1 and abseil with 20250127.0 (see `cmake/ThirdPartyPackages.cmake`). Click a link to view the corresponding
workflow run.

## Table 1: Ubuntu + GCC

| | ubuntu-22.04/gcc-11 | ubuntu-22.04/gcc-12 | ubuntu-22.04/gcc-13 | ubuntu-24.04/gcc-14 | ubuntu-24.04/gcc-15 | ubuntu-24.04/gcc-16 |
|---|---|---|---|---|---|---|
| **With-Conan** | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491172248) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491175466) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49962448752) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491178035) | [passed](https://github.com/yhmo/milvus-sdk-cpp/actions/runs/49255862447) | [passed](https://github.com/yhmo/milvus-sdk-cpp/actions/runs/48488033200) |
| **No-Conan** | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491173847) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491176633) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49478529920) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49491179415) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49478528310) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49455375802) |

## Table 2: macOS + Clang

| | macos-15/clang-15 | macos-15/clang-16 | macos-26/clang-17 | macos-26/clang-19 | macos-26/clang-22 | macos-26/clang-23 |
|---|---|---|---|---|---|---|
| **With-Conan** | unsupported | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49973629918) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49493563370) | [passed](https://github.com/yhmo/milvus-sdk-cpp/actions/runs/48495556038) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49522665498) | [passed](https://github.com/yhmo/milvus-sdk-cpp/actions/runs/48495554974) |
| **No-Conan** | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49493562787) | | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49522664498) | [passed](https://github.com/yhmo/milvus-sdk-cpp/actions/runs/49231291347) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49455374656) | [passed](https://github.com/milvus-io/milvus-sdk-cpp/actions/runs/49478530740) |

## Table 3: Regular CI (`main.yaml`)

| Job | Environment | Compiler |
|---|---|---|
| Ubuntu 20.04 | container `ubuntu:20.04` | gcc 9 |
| Fedora 39 | container `fedora:39` | gcc 13 |
| Coverage | `ubuntu-22.04` hosted | gcc 11 |
| macOS 15 | `macos-15` hosted | Apple clang (Xcode 16) |
| Windows 2022 | `windows-2022` hosted | MSVC (VS2022, v143) |

The CI matrix uses each runner/container's native compiler; the higher/version-specific toolchains (gcc-12/14/15/16,
Homebrew clang 17/19/22/23) are covered by the try-build matrices above instead.

## Notes

- The regular CI matrix (`main.yaml`) covers additional environments, but not both dependency paths everywhere:
  Ubuntu 20.04 (gcc 9), Fedora 39 (gcc 13), and macOS 15 (Apple clang) build with-conan only; Windows 2022
  (MSVC) builds no-conan (FetchContent superbuild).
- Rows record the run that passed for that compiler/runner combination; build types vary by run (Debug for the
  earlier runs, Release for the newer no-conan entries). The single non-passing cell (`macos-15/clang-15`
  With-Conan) is marked unsupported; all other cells are validated.
- macOS arm64 hosted runners are scarce; try-build runs against macOS should be dispatched from an org repository
  (`milvus-io/milvus-sdk-cpp`) to reliably obtain a runner.
- `macos-15/clang-15` (With-Conan) is marked unsupported: clang-15 is too old for the macOS 15.5 SDK, and the
  Conan-managed c-ares/1.34.9 fails to compile `ares_sysconfig_mac.c` (SystemConfiguration's `SCPreferences.h`
  references `AuthorizationRef` without including `<Security/Authorization.h>`). The no-conan path passes because
  gRPC's vendored c-ares avoids that header. This is an upstream clang-15/SDK limitation, not a milvus-sdk-cpp
  issue.
