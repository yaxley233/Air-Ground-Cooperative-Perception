#!/usr/bin/env bash
# Build the four CPU libraries used by the woodland profiles.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runtime/{navigation,offroad}
build_library() {
    "${CXX:-g++}" -O3 -std=c++17 -fPIC -shared -fopenmp -ffp-contract=off \
        -Wall -Wextra "src/uav_ugv_fusion/$1.cpp" -o "runtime/$2.so"
}
build_library cloud_reuse navigation/libcloud_reuse
build_library navigation_batch navigation/libnavigation_batch
build_library navigation_terrain navigation/libnavigation_terrain_v2
build_library surface_batch offroad/libsurface_evidence
