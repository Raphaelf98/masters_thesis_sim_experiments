#!/bin/bash

REMOTE_HOST="hal-9000.lis.tu-berlin.de"
REMOTE_USER="raphael"
REMOTE_PATH="/home/raphael/thesis/thesis_experiments/remote_inference"
LOCAL_PATH="/home/raphael/LIS/thesis/thesis_experiments/remote_inference"
SERVER_SCRIPT="inference_server.py"
SSH_KEY="$HOME/.ssh/id_rsa"
CONDA_ENV="graspness_cuda_env"

# Try sourcing Conda manually
# Update this path to your actual miniconda path if it's different
CONDA_SETUP="source /home/raphael/miniconda3/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}"

SSH_COMMAND="${CONDA_SETUP} && cd ${REMOTE_PATH} && python ${SERVER_SCRIPT}"
echo "Launching ssh port setup script..."\

python "${LOCAL_PATH}/ssh_tunnel_setup.py"

echo "Launching inference server on ${REMOTE_HOST}..."

ssh -i ${SSH_KEY} -X -t ${REMOTE_USER}@${REMOTE_HOST} "${SSH_COMMAND}"

echo "SSH connection closed."
