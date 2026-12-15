#!/usr/bin/env bash
# Run from examples/diploid with a fresh results directory and the two rice repos.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
folder=$(realpath "$1")
rice=$(realpath "$2")
mkdir -p "$folder/log"
gcc -O3 -march=native -ffast-math -shared -fPIC bridge.c -o bridge.so -lm
uv run pytest -q test_diploid.py
uv run python prepare.py "$folder" --rice "$rice" --human "$folder/human.gz"
uv run python diagnose.py "$folder" > "$folder/diag.csv"
uv run python human_beagle.py "$folder" "$rice/rice-arg-prototype/work/beagle.jar" > "$folder/beagle.jsonl"

measure() {
    local label="$1-$2-$3-$4"
    if [[ $5 == merge ]]; then label+="-merge"; fi
    if [[ $6 != 1 ]]; then label+="-s$6"; fi
    local args=()
    if [[ $5 == merge ]]; then args+=(--merge); fi
    uv run python run.py "$folder" "$1" "$2" "$3" "$4" --rice "$rice" --stride "$6" "${args[@]}" > "$folder/log/$label"
}

for name in sim human rice; do
    uv run python baseline.py "$folder" "$name" --rice "$rice" > "$folder/$name.jsonl"
    for i in {0..7}; do
        measure "$name" "$i" 64 0 dense 1
        for k in 1 4 16; do
            measure "$name" "$i" 64 "$k" beam 1
            measure "$name" "$i" 64 "$k" merge 1
        done
        if [[ $name == rice ]]; then measure rice "$i" 37870 2 merge 1; fi
        if [[ $name == human ]]; then measure human "$i" 4992 4 merge 1; fi
    done
    for i in 0 3; do
        measure "$name" "$i" 64 0 dense 4
        measure "$name" "$i" 64 4 merge 4
    done
done
for i in 0 3; do
    for k in 1 2; do measure rice "$i" 37870 "$k" beam 1; done
done
measure rice 5 37870 16 merge 1
uv run python summarize.py "$folder"
