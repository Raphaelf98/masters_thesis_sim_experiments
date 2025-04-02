import subprocess
import time

# Remote server details
REMOTE_USER = "raphael"
REMOTE_HOST = "hal-9000.lis.tu-berlin.de"

# Port mapping (local_port, remote_port)
PORTS = [
     (5555, 5555),
    (6000, 6000),  # TFContactGraspNet
    (6007, 6007),  # GSNet
    (6002, 6002),  # ContactGraspNet
    (6003, 6003),  # ContactFormer
]

# Build SSH command
def build_ssh_command(local_port, remote_port):
    return [
        "ssh",
        "-f",                      # Run in background
        "-N",                      # Don't execute remote command
        "-L", f"{local_port}:localhost:{remote_port}",
        f"{REMOTE_USER}@{REMOTE_HOST}"
    ]

# Launch tunnels
for local_port, remote_port in PORTS:
    try:
        print(f"Opening SSH tunnel: localhost:{local_port} -> {REMOTE_HOST}:{remote_port}")
        subprocess.run(build_ssh_command(local_port, remote_port), check=True)
        time.sleep(0.5)
    except subprocess.CalledProcessError as e:
        print(f"Failed to open tunnel for port {remote_port}: {e}") 