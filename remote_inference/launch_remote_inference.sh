#!/bin/bash

# Configuration
REMOTE_HOST="remote_server_hostname"  # Replace with your remote server hostname or IP
REMOTE_USER="username"                # Replace with your remote username
REMOTE_PATH="/path/to/server"         # Replace with the path to the server.py directory
SERVER_SCRIPT="server.py"             # The name of the server script
SSH_KEY="~/.ssh/id_rsa"               # Path to your SSH key (optional)

# Command to execute
SSH_COMMAND="cd ${REMOTE_PATH} && python ${SERVER_SCRIPT}"

echo "Launching inference server on ${REMOTE_HOST}..."

# Connect via SSH and launch the server
# -t forces pseudo-terminal allocation for interactive programs
ssh -i ${SSH_KEY} -t ${REMOTE_USER}@${REMOTE_HOST} "${SSH_COMMAND}"

echo "SSH connection closed."
