import subprocess
import sys
import time

py = sys.executable
server = subprocess.Popen([py, "federated/server/flower_server.py"])
time.sleep(10)
clients = [subprocess.Popen([py, "federated/client/flower_client.py", str(i)])
           for i in (1, 2, 3)]

try:
    while server.poll() is None:
        if any(c.poll() not in (None, 0) for c in clients):
            print("A CLIENT FAILED. Copy the messages above and send them.")
            break
        time.sleep(1)
    else:
        for c in clients:
            c.wait(timeout=60)
        print("FINISHED")
finally:
    for p in clients + [server]:
        if p.poll() is None:
            p.kill()
