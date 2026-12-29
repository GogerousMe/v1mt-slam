#!/usr/bin/env bash
# lxm2: build the RGB loader with Motion Energy source for RTX A5000.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
cuda=/usr/local/cuda-11.4
carl="$HOME/git/CARLsim6"
me="$carl/external/MotionEnergy-master/cppME/cppME"
visual="$carl/tools/visual_stimulus"
net="$carl/projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat"
loader="$root/v1mt/v1mt_wyq/src/v1toCDS1_LoadSimulation.cpp"
expected=4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f

required=("$cuda/bin/nvcc" "$cuda/lib64/libcudart.so" "$cuda/lib64/libcurand.so.10"
          "$me/src/motion_energy.cu" "$me/inc/motion_energy.h" "$carl/libcarlsim.so.6.1.0"
          "$visual/libcarlsim-visual-stimulus.so" "$net" "$loader" scripts/m0/c0_pilot.py)
for file in "${required[@]}"
do
    if [[ ! -s "$file" ]]; then
        echo "Missing or empty: $file" >&2
        exit 1
    fi
done
printf '%s  %s\n' "$expected" "$net" | sha256sum --check -
pkg-config --exists opencv4 || { echo "Missing opencv4.pc" >&2; exit 1; }
read -r -a opencv_flags <<< "$(pkg-config --cflags opencv4)"
read -r -a opencv_libs <<< "$(pkg-config --libs opencv4)"
build=$(mktemp -d "$root/.c0-sm86.XXXXXXXX")
echo "BUILD=$build"
exec > >(tee "$build/build.log") 2>&1
export LD_LIBRARY_PATH="$cuda/lib64:$carl:$visual:/usr/local/lib"
includes=("-I$me/inc" "-I$me/src" "-I$cuda/include" "-I$cuda/samples/common/inc"
          "-I/usr/local/include" "-I/usr/local/inc" "-I/opt/CARL/ME/inc")
binary="$build/LoadSimulation"
"$cuda/bin/nvcc" --version
sha256sum "$me/src/motion_energy.cu" "$me/inc/motion_energy.h" "$loader"
echo "Compiling Motion Energy for sm_86"
"$cuda/bin/nvcc" -ccbin g++ -std=c++14 -arch=sm_86 "${includes[@]}" -c "$me/src/motion_energy.cu" -o "$build/me.o"
echo "Linking LoadSimulation"
libs=("$carl/libcarlsim.so.6.1.0" "$visual/libcarlsim-visual-stimulus.so"
      -L"$cuda/lib64" -lcurand -lcudart "${opencv_libs[@]}" -pthread)
g++ -std=c++14 "${includes[@]}" "${opencv_flags[@]}" "$loader" "$build/me.o" "${libs[@]}" -o "$binary"
ldd "$binary" | tee "$build/ldd.txt"
if grep -q 'not found' "$build/ldd.txt"; then
    echo "Unresolved runtime dependency" >&2
    exit 1
fi
for lib in libcudart libcurand; do
    if ! grep -F "$lib.so" "$build/ldd.txt" | grep -Fq "$cuda/lib64/"; then
        echo "Check CUDA runtime selection for $lib" >&2
        exit 1
    fi
done

mkdir -p experiments/runs
prefix="$root/experiments/runs/$(date +%Y%m%d_%H%M)__synthetic-motion__c0__rgb-pilot-sm86"
for number in {01..99}; do
    run="${prefix}__r$number"
    if [[ ! -e "$run" ]]; then break; fi
done
echo "PILOT=$run"
if ! python3 scripts/m0/c0_pilot.py "$run" --binary "$binary" --network "$net"; then
    for log in "$run"/*/simulation.log; do
        if [[ -f "$log" ]]; then
            echo "$log"
            tail -n 35 "$log"
        fi
    done
    exit 1
fi
cat "$run/summary.json"
echo
wc -l "$run"/*/response.txt
