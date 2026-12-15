#!/bin/bash
# parameters for slurm
#SBATCH -c 2                          # number of cores, 1
#SBATCH --gres=gpu:1                  # number of gpus 1, remove if you don't use gpu's
#SBATCH --mem=1gb                     # Job memory request
#SBATCH --mail-type=END,FAIL          # email status changes (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=1:00:00                # time limit 1h

hostname

module load nvidia/cuda-10.1 
module load miniconda3/25.7 

# Scratch folder location
ScratchDir="/local/${SLURM_JOBID}"
 
# cleanup function of compute node
cleanup_node()
  {
  # Clean up on the compute node !
  cd ${SLURM_SUBMIT_DIR}
  if [ -d "$ScratchDir" ]; then
    echo "'$ScratchDir' found and removing files."
    rm -rf $ScratchDir
  else
    echo "Warning: '$ScratchDir' NOT found."
  fi
  }
 
# Activate trap for EXIT, SIGINT and SIGTERM
trap cleanup_node EXIT SIGINT SIGTERM
 
# Create a directory for this job on the node
if [ -d "$ScratchDir" ]; then
   echo "'$ScratchDir' already found !"
else
   echo "'$ScratchDir' not found, creating !"
   mkdir $ScratchDir
fi

echo "Gpu devices                 : "$CUDA_VISIBLE_DEVICES
echo "Starting worker: "
 
cp -r ${SLURM_SUBMIT_DIR}/* $ScratchDir 
cd $ScratchDir

python -m exploration.train --out ./out --episodes 100 --device cuda

cp -r ./out ${SLURM_SUBMIT_DIR}/out-${SLURM_JOBID}
cp -r ./runs ${SLURM_SUBMIT_DIR}/out-${SLURM_JOBID}
