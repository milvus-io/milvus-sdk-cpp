import os

# Single source of truth for the tutorial-pinned SDK version. Bump this in the
# release-prep commit (Prepare for vX.Y.Z).
MILVUS_SDK_DEFAULT_VERSION = "3.0.6"


def milvus_sdk_requires():
    version = os.getenv("MILVUS_SDK_VERSION", MILVUS_SDK_DEFAULT_VERSION)
    if version.startswith("v"):
        version = version[1:]
    user = os.getenv("MILVUS_SDK_USER", "milvus")
    channel = os.getenv("MILVUS_SDK_CHANNEL", "dev")
    return f"milvus-sdk-cpp/{version}@{user}/{channel}"
