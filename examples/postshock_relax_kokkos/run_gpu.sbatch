#!/bin/bash
# Runs the post-shock example on one GPU, then checks cell 0 against
# adiabatic.py's solution. Edit the account and the paths, then:
#     sbatch run_gpu.sbatch
#SBATCH --job-name=postshock-kokkos
#SBATCH --account=bflp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00

# The build directory of the CUDA build (see README.txt, step 3), and a
# directory for the output.
BUILD_DIR=${BUILD_DIR:-$PWD/build-cuda}
OUTPUT_DIR=${OUTPUT_DIR:-$PWD/output}
mkdir -p "$OUTPUT_DIR"

srun "$BUILD_DIR/postshock" \
    --num-cells 50000 --num-steps 2000 --output-dir "$OUTPUT_DIR"

# Optional, if adiabatic.py has been run (README.txt, step 5):
# python compare.py --reference examples_postshock_relax_adiabatic_plato.dat \
#                   --history "$OUTPUT_DIR/cell_zero_history.dat"
