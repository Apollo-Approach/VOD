import paramiko
from scp import SCPClient
import os

def deploy():
    host = os.environ.get('API_SERVER_IP', 'remote_api_ip')
    user = os.environ.get('API_SERVER_USER', 'user')
    password = os.environ.get('API_SERVER_PASS', 'password')
    project_dir = os.environ.get('API_SERVER_PROJECT_DIR', f'/home/{user}/vod_api')

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=password)

    # SCP the file to home directory
    with SCPClient(ssh.get_transport()) as scp:
        scp.put('api_server.py', remote_path=f'/home/{user}/api_server.py')
        print("SCP successful.")

    # Move the file and rebuild the docker image using sudo
    command = f"echo '{password}' | sudo -S cp /home/{user}/api_server.py {project_dir}/api_server.py && cd {project_dir} && echo '{password}' | sudo -S docker compose up -d --build"
    stdin, stdout, stderr = ssh.exec_command(command)
    print(stdout.read().decode())
    print(stderr.read().decode())
    ssh.close()

if __name__ == '__main__':
    deploy()
