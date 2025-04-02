import subprocess
import time
import argparse
import psutil
import socket

# Remote server details
REMOTE_USER = "raphael"
REMOTE_HOST = "hal-9000.lis.tu-berlin.de"

# Port mapping (local_port, remote_port)
PORTS = [
    (5555, 5555),
    (5556, 5556),  # TFContactGraspNet
    (5557, 5557),  # GSNet
    (5558, 5558),  # ContactGraspNet
    (5559, 5559),  # ContactFormer
]

def is_port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0

def kill_process_on_port(port):
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            for conn in proc.connections(kind='inet'):
                if conn.laddr.port == port:
                    print(f"Killing process {proc.pid} using port {port}")
                    proc.kill()
                    break
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue

def build_ssh_command(local_port, remote_port):
    return [
        "ssh", "-f", "-N",
        "-o", "ExitOnForwardFailure=yes",
        "-L", f"{local_port}:localhost:{remote_port}",
        f"{REMOTE_USER}@{REMOTE_HOST}"
    ]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kill", action="store_true", help="Kill any process using the listed ports and exit")
    args = parser.parse_args()

    for local_port, remote_port in PORTS:
        print(f"[Setup] Checking port {local_port}...")
        if args.kill:
            kill_process_on_port(local_port)
            continue
        if is_port_in_use(local_port):
            print(f"[Warning] Port {local_port} is in use.")
            print(f"[Warning] Skipping tunnel setup for port {local_port} (already in use)")
            continue

        if args.kill:
            continue  # Don't start tunnels in kill-only mode

        try:
            print(f"[Info] Opening SSH tunnel: localhost:{local_port} -> {REMOTE_HOST}:{remote_port}")
            subprocess.run(build_ssh_command(local_port, remote_port), check=True)
            print(f"[Success] Tunnel established on port {local_port}\n")
        except subprocess.CalledProcessError as e:
            print(f"[Error] Failed to open tunnel on port {local_port}: {e}\n")