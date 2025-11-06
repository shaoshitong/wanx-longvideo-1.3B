import paramiko
import subprocess
import json
from datetime import datetime
import re
import os
import time
import fire

# node_dict = {
#     245: '10.16.4.244',
#     632: '10.16.6.119',
#     # 816: '10.16.7.47',
#     # 830: '10.16.7.61', 
#     # 863: '10.16.7.94',
#     872: '10.16.7.103',
#     911: '10.16.7.142',
#     926: '10.16.7.157',
# }

# node_dict = {
#     816: '10.16.7.47',
#     830: '10.16.7.61', 
#     863: '10.16.7.94',
# }
node_dict = {
    # Rack 1
    'pg12b-1-1': '10.166.203.11',
    'pg12b-1-2': '10.166.203.12',
    'pg12b-1-3': '10.166.203.13',
    'pg12b-1-4': '10.166.203.14',
    
    # Rack 2
    'pg12b-2-1': '10.166.203.21',
    'pg12b-2-2': '10.166.203.22',
    'pg12b-2-3': '10.166.203.23',
    'pg12b-2-4': '10.166.203.24',
    
    # Rack 3
    'pg12b-3-1': '10.166.203.31',
    'pg12b-3-2': '10.166.203.32',
    'pg12b-3-3': '10.166.203.33',
    'pg12b-3-4': '10.166.203.34',
    
    # Rack 4
    'pg12b-4-1': '10.166.203.41',
    'pg12b-4-2': '10.166.203.42',
    'pg12b-4-3': '10.166.203.43',
    'pg12b-4-4': '10.166.203.44',
    
    # Rack 14
    'pg12b-14-1': '10.166.203.141',
    'pg12b-14-2': '10.166.203.142'
}

def ssh_connection(hostname, username, password=None, key_filename=None):
    """
    Establish SSH connection to the remote server
    """
    try:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        
        # Connect using either password or key
        if password:
            client.connect(hostname, username=username, password=password)
        elif key_filename:
            client.connect(hostname, username=username, key_filename=key_filename)
        else:
            raise ValueError("Either password or key_filename must be provided")
        
        return client
    except Exception as e:
        print(f"SSH Connection Error: {e}")
        return None

def get_user_processes(ssh_client, username):
    """
    Get all processes for a specific user
    """
    try:
        stdin, stdout, stderr = ssh_client.exec_command(f"ps -u {username}")
        processes = stdout.read().decode('utf-8').strip().split('\n')[1:]
        return [process.split() for process in processes]
    except Exception as e:
        print(f"Error getting processes: {e}")
        return []

def get_tmux_sessions(ssh_client, username):
    """
    Retrieve tmux session contents from all windows
    """
    try:
        # List tmux sessions
        stdin, stdout, stderr = ssh_client.exec_command(f"tmux list-sessions")
        sessions = stdout.read().decode('utf-8').strip().split('\n')
        
        # Get contents of each session and its windows
        session_contents = []
        for session in sessions:
            session_name = session.split(':')[0]
            if session_name != 'video_clip':
                continue
                
            # List windows in this session
            stdin, stdout, stderr = ssh_client.exec_command(f"tmux list-windows -t {session_name}")
            windows = stdout.read().decode('utf-8').strip().split('\n')
            
            windows_content = []
            for window in windows:
                window_id = window.split(':')[0]
                # Get content from each window
                stdin, stdout, stderr = ssh_client.exec_command(f"tmux capture-pane -t {session_name}:{window_id} -p")
                content = stdout.read().decode('utf-8').strip()
                windows_content.append({
                    'window_id': window_id,
                    'content': content
                })
                
            session_contents.append({
                'session_name': session_name,
                'windows': windows_content
            })
        
        return session_contents
    except Exception as e:
        print(f"Error getting tmux sessions: {e}")
        return []

def get_gpu_info(ssh_client):
    """
    Get GPU information using nvidia-smi
    """
    try:
        stdin, stdout, stderr = ssh_client.exec_command('nvidia-smi')
        result = stdout.read().decode('utf-8')
        gpu_info = []
        
        # Parse GPU memory usage
        gpu_memory_matches = re.findall(r'(\d+)MiB\s+/\s+(\d+)MiB', result)
        
        for i, (used, total) in enumerate(gpu_memory_matches):
            gpu_info.append({
                'gpu_id': i,
                'used_memory_mb': int(used),
                'total_memory_mb': int(total),
                'used_memory_gb': round(int(used) / 1024, 2),
                'total_memory_gb': round(int(total) / 1024, 2)
            })
        
        return gpu_info
    except Exception as e:
        print(f"Error getting GPU info: {e}")
        return []

def get_system_resources(ssh_client):
    """
    Get CPU and memory usage
    """
    try:
        # CPU Usage
        cpu_percent_list = []
        for i in range(5):
            stdin, stdout, stderr = ssh_client.exec_command('top -bn1')
            cpu_usage = stdout.read().decode('utf-8')
            cpu_percent = float(re.search(r'%Cpu\(s\):\s*(\d+\.\d+)', cpu_usage).group(1))
            cpu_percent_list.append(cpu_percent)
            time.sleep(1)
        
        # Memory Usage
        stdin, stdout, stderr = ssh_client.exec_command('free -b')
        memory_info = stdout.read().decode('utf-8')
        memory_lines = memory_info.split('\n')
        mem_line = [line for line in memory_lines if 'Mem:' in line][0].split()
        
        total_memory = int(mem_line[1]) / (1024 * 1024 * 1024)  # Convert to GB
        used_memory = int(mem_line[2]) / (1024 * 1024 * 1024)  # Convert to GB
        free_memory = int(mem_line[3]) / (1024 * 1024 * 1024)  # Convert to GB
        available_memory = int(mem_line[6]) / (1024 * 1024 * 1024)  # Convert to GB
        memory_free_percent = (free_memory / total_memory) * 100
        memory_available_percent = (available_memory / total_memory) * 100
        
        return {
            'cpu_percent': cpu_percent_list,
            'memory_total_gb': round(total_memory, 2),
            'memory_used_gb': round(used_memory, 2),
            'memory_free_gb': round(free_memory, 2),
            'memory_available_gb': round(available_memory, 2),
            'memory_free_percent': round(memory_free_percent, 2),
            'memory_available_percent': round(memory_available_percent, 2)
        }
    except Exception as e:
        print(f"Error getting system resources: {e}")
        return {}

def main(node_name, node_idx, cmd, codebase, stage, folder, npz_per_node):
    # SSH Connection Parameters (replace with your actual details)
    HOSTNAME = node_name 
    USERNAME = 'hongwei'
    USERNAME = 'user'
    PASSWORD = None  # Use None if using key-based authentication
    KEY_FILENAME = f'/home/{USERNAME}/.ssh/id_rsa'  # Optional: Path to SSH key

    # Establish SSH Connection
    ssh_client = ssh_connection(HOSTNAME, USERNAME, key_filename=KEY_FILENAME)
    
    if not ssh_client:
        print("Failed to establish SSH connection.")
        return

    try:
        # cmd = '/mnt/weka/xl_workspace/summit/video-dit/tools/data_preprocess/run_process_video.sh'
        tmux_name = 'video_sample'
        commands = [
        f'tmux new-session -d -s {tmux_name}',
        # 'tmux send-keys -t video_clip_xl "pgrep -f preprocess_pipeline_ray.py | xargs kill -9" C-m', 
        f'tmux send-keys -t {tmux_name} "bash {cmd} {node_idx} {codebase} {stage} {folder} {npz_per_node}" C-m', 
        ]
        for command in commands:
            print(command)
            stdin, stdout, stderr = ssh_client.exec_command(command)
            print(stdout.read().decode('utf-8')) 
        
    except Exception as e:
        print(f"Monitoring Error: {e}")
    
    
    finally:
        # Close SSH connection
        if ssh_client:
            ssh_client.close()


def run(
    cmd, 
    codebase, 
    stage='video_sample',
    folder='',
    npz_per_node=2,
):
    # get all nodes 
    output = subprocess.check_output('scontrol show node', shell=True).decode('utf-8')
    node_names = []
    for line in output.split('\n'):
        # print('run on ', line)
        if 'NodeName=' in line:
            node_name = line.split('NodeName=')[1].strip()
            node_name = node_name.split(' ')[0]
            node_names.append(node_name)
    
    # node_names = [node_names[0]]
    node_idx = 0
    print('run on ', node_names)
    for node_name in node_names:
        main(node_name, node_idx, cmd, codebase, stage, folder, npz_per_node)
        node_idx += 1
        
if __name__ == "__main__":
    fire.Fire(run)