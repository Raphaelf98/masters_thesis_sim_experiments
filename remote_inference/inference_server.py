import zmq
import subprocess
import pickle
import signal
import sys
import atexit
import threading
import os
import time
import socket as pysocket
import psutil

# -------- Configuration --------
MODEL_CONFIGS = {
    0: ('original_contact_graspnet_env', '/home/raphael/thesis/thesis_experiments/remote_inference/tf_contact_grasp_net_inference.py', 5556),
    1: ('graspness_cuda_env', '/home/raphael/thesis/thesis_experiments/remote_inference/gsnet_inference.py', 5557),
    2: ('contact_former', '/home/raphael/thesis/thesis_experiments/remote_inference/contact_grasp_net_inference.py', 5558),
    3: ('contact_former', '/home/raphael/thesis/thesis_experiments/remote_inference/contact_former_inference.py', 5559),
}
GPU = "1" 
env_vars = os.environ.copy()
env_vars["CUDA_VISIBLE_DEVICES"] = GPU 
LAUNCHER_PORT = 5555
context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind(f"tcp://127.0.0.1:{LAUNCHER_PORT}")
env_vars["PYTHONUNBUFFERED"] = "1"
running_processes = {}
current_model_id = None

# -------- Cleanup --------
def kill_process_tree(pid):
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            print(f"[Launcher] Killing child PID {child.pid}")
            child.kill()
        print(f"[Launcher] Killing parent PID {parent.pid}")
        parent.kill()
    except psutil.NoSuchProcess:
        print(f"[Launcher] Process {pid} already exited.")

def stop_process(model_id):
    proc = running_processes.get(model_id)
    if proc and proc.poll() is None:
        print(f"[Launcher] Terminating model ID {model_id} (PID {proc.pid})...")
        kill_process_tree(proc.pid)
        running_processes.pop(model_id, None)

def cleanup():
    print("[Launcher] Cleaning up all subprocesses...")
    for model_id in list(running_processes.keys()):
        stop_process(model_id)
    print("[Launcher] Cleanup complete.")

# -------- Crash Monitoring --------
def monitor_process(model_id, proc, log_path):
    proc.wait()
    if proc.returncode != 0:
        print(f"[CRASH] Model ID {model_id} (PID {proc.pid}) exited unexpectedly with return code {proc.returncode}.")
        print(f"[CRASH] Check logs at {log_path} for details.")
    else:
        print(f"[INFO] Model ID {model_id} exited normally.")
    running_processes.pop(model_id, None)

# -------- Launch --------
def launch_model(model_id,ckpt_dir,name, config_file,  env, script, port):
    log_file = f"model_{model_id}_log.txt"
    log_path = os.path.join(os.getcwd(), log_file)

    print(f"[Launcher] Launching model ID {model_id}")
    print(f"           Ckpt  {ckpt_dir}")
    print(f"           Name  {name}")
    print(f"           Cfg  {config_file}")
    print(f"           Env:    {env}")
    print(f"           Script: {script}")
    print(f"           Port:   {port}")
    print(f"           Log:    {log_path}")

    try:
        cmd = f"conda run -n {env} python {script} --port {port} --name {name} --ckpt_dir {ckpt_dir} --config_file {config_file}"
        with open(log_path, "w") as logfile:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                stdout=logfile,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                preexec_fn=os.setsid,
                 env=env_vars
            )
            running_processes[model_id] = proc
            print(f"[Launcher] Model ID {model_id} launched with PID {proc.pid}")
            print(f"[Launcher] Logs redirected to {log_path}")

            threading.Thread(
                target=monitor_process, args=(model_id, proc, log_path), daemon=True
            ).start()

    except Exception as e:
        print(f"[Launcher] Failed to launch model {model_id}: {e}")

# -------- Signal Handling --------
atexit.register(cleanup)
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

print(f"[Launcher] Ready. Listening for model launch requests on port {LAUNCHER_PORT}...")

# -------- Main Loop --------
try:
    while True:
        message = socket.recv()
        print(f"\n[Launcher] Received request...")
        try:
            data = pickle.loads(message)
            model_id = data.get("model_id")
            ckpt_dir = data.get('ckpt_dir')
            name = data.get('name')
            config_file = data.get('config_file')

            print(f"[Launcher] Requested model ID: {model_id}")
            if model_id not in MODEL_CONFIGS:
                error_msg = f"Invalid model ID: {model_id}"
                print(f"[Launcher] {error_msg}")
                socket.send(pickle.dumps({'status': 'error', 'message': error_msg}))
                continue

            if current_model_id is not None and current_model_id != model_id:
                print(f"[Launcher] Switching models: stopping model {current_model_id} before starting model {model_id}")
                stop_process(current_model_id)

            env, script, port = MODEL_CONFIGS[model_id]
            proc = running_processes.get(model_id)

            if proc is None or proc.poll() is not None:
                if proc is not None:
                    print(f"[Launcher] Detected dead process for model ID {model_id}, restarting...")
                launch_model(model_id, ckpt_dir,name, config_file, env, script, port)
                current_model_id = model_id
                socket.send(pickle.dumps({'status': 'running', 'port': port}))
            else:
                print(f"[Launcher] Model ID {model_id} already running with PID {proc.pid}")
                current_model_id = model_id
                socket.send(pickle.dumps({'status': 'already running', 'port': port}))
        except Exception as e:
            print(f"[Launcher] Error processing request: {e}")
            socket.send(pickle.dumps({'status': 'error', 'message': str(e)}))

except Exception as e:
    print(f"[Launcher] Fatal exception: {e}")
    sys.exit(1)