# Setup remote inference server
Reset of Ports (necessary if ports open)
```
python ssh_tunnel_setup.py --kill
```
Open Port for Remote inference communication
```
python ssh_tunnel_setup.py
```
Launch remote inference
```
sh launch_remote_inference.sh
```