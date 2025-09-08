import threading
import time
import traceback
import tarfile
import docker
import re
import os
from docker.models.containers import Container
from pathlib import Path
from io import BytesIO
from src.config import GEN_TESTS, TEMP_PATH
from src.swebench import get_test_command
from src.instance_logger import InstanceLogger


def list_images(client: docker.DockerClient):
    return {tag for i in client.images.list(all=True) for tag in i.tags}


def find_image_instance(client: docker.DockerClient, instance_id: str):
    images = list_images(client)
    matched_images = [s for s in images if re.match(rf'sweb\.eval\.\w+\.{instance_id}', s[:s.find(":")])]
    if not matched_images:
        InstanceLogger().get_logger().warning(f"No matched image found for {instance_id}. ")
        return None
    else:
        matched = matched_images[0]
        InstanceLogger().get_logger().info(f"Matched image found for {instance_id}: {matched}")
        return matched


def create_container(client: docker.DockerClient, image_name: str, net_work_host: bool = False, max_retry: int = 10):
    InstanceLogger().get_logger().info(f"Starting container from image '{image_name}'...")
    container = None
    while max_retry > 0:
        max_retry -= 1
        try:
            if not net_work_host:
                container = client.containers.create(
                    image=image_name,
                    user="root",
                    detach=True,
                    command="tail -f /dev/null",
                    mem_limit="300G",
                    nano_cpus=int(10 * 1e9)
                )
            else:
                container = client.containers.create(
                    image=image_name,
                    user="root",
                    detach=True,
                    command="tail -f /dev/null",
                    mem_limit="300G",
                    nano_cpus=int(10 * 1e9),
                    network="host"
                )
            container.start()
            break
        except:
            InstanceLogger().get_logger().error(
                f"Failed to start container, retrying...\n"
                f"{traceback.format_exc()}"
            )
            time.sleep(60)
    if container is None:
        raise Exception("Failed to start container. Aborting.")
    InstanceLogger().get_logger().info(f"Container '{container.id[:12]}' started.")
    return container


def container_run(container: Container, cmd: str, cwd: str = "/", no_stdout: bool = False):
    InstanceLogger().get_logger().info(f"Running \"{cmd}\" in the container. ")
    try:
        exit_code, (stdout, stderr) = container.exec_run(
            cmd,
            workdir=cwd,
            user="root",
            demux=True
        )
        stdout_str = stdout.decode('UTF-8') if stdout is not None else ""
        stderr_str = stderr.decode('UTF-8') if stderr is not None else ""
    except:
        exit_code = 1
        stdout_str = ""
        stderr_str = traceback.format_exc()

    if not no_stdout:
        InstanceLogger().get_logger().info(
            f"Running cmd returns {exit_code} with \n\n[stdout]\n\n{stdout_str} \n\n[stderr] \n\n{stderr_str}")
    else:
        InstanceLogger().get_logger().info(
            f"Running cmd returns {exit_code} with \n\n[stderr] \n\n{stderr_str}")  # do not print stdout: too long
    return exit_code, stdout_str, stderr_str


def container_ls(container: Container, cwd: str):
    _, stdout_str, _ = container_run(container, "ls", cwd)
    return re.split(r'\s+', stdout_str)


def container_cat(container: Container, file_absolute_path: str):
    cmd = f"cat {file_absolute_path}"
    _, stdout_str, _ = container_run(container, cmd, "/", True)
    return stdout_str


def container_rm(container: Container, file_absolute_path: str):
    cmd = f"rm -rf {file_absolute_path}"
    container_run(container, cmd, "/")


def container_list_all_relative(container: Container, dir_absolute_path: str):
    cmd = "find . -type f"
    _, stdout_str, _ = container_run(container, cmd, dir_absolute_path, True)
    return [s.strip()[2:] for s in stdout_str.splitlines(keepends=False) if len(s.strip()) > 2]


def container_create_text(container: Container, text: str, target_path: str, tmp_path: str = None):
    if tmp_path is None:
        tmp_path = os.path.join(TEMP_PATH, f"tmpfile_{str(time.time()).replace('.', '_')}")
    tmp_file = Path(tmp_path)
    tmp_file.write_text(text)
    copy_to_container(container, tmp_file, Path(target_path))


def container_test(container: Container, repo_path: str, test_path_relative: str, instance_id: str, gen_test_file: str,
                   repo: str, version: str, time_tag: float, timeout: int):
    # prepare new python test file
    time_id = str(time_tag).replace("-", "_").replace(".", "_")
    test_file_name = f"{instance_id}_{time_id}".replace("-", "_").replace(".", "_") + ".py"
    test_file_path = os.path.join(repo_path, test_path_relative, test_file_name)

    container_create_text(
        container=container,
        text=gen_test_file,
        target_path=test_file_path,
        tmp_path=os.path.join(GEN_TESTS, test_file_name)
    )

    return container_run_test(
        container=container,
        test_file_name=test_file_name,
        repo_path=repo_path,
        gen_test_file=gen_test_file,
        test_path_relative=test_path_relative,
        repo=repo,
        version=version,
        timeout=timeout
    )


def container_run_test(container: Container, test_file_name: str | None, repo_path: str, gen_test_file: str = "",
                       test_script: str = "", test_path_relative: str = "", repo: str = "", version: str = "",
                       timeout: int = 1200, new_test: bool = False):
    # prepare test script
    eval_script = f"""\
    #!/bin/bash
    set -uo pipefail
    cd {repo_path}
    source /opt/miniconda3/bin/activate
    conda activate testbed
    {get_test_command(repo, version, [os.path.join(test_path_relative, test_file_name)] if test_file_name is not None else [], new_test)
    if not test_script else test_script}
    """
    container_create_text(
        container=container,
        text=eval_script,
        target_path="/tmp/my_eval.sh",
        tmp_path=os.path.join(TEMP_PATH, f"my_eval_{str(time.time()).replace('.', '_')}.sh")
    )

    # running test
    InstanceLogger().get_logger().info(f'Running {test_file_name} in {repo_path}: \n[EVAL SCRIPTS]\n\n{eval_script}\n\n'
                                       f'[TEST FILE]\n\n{gen_test_file}\n\n')
    test_output, timed_out, total_runtime = exec_run_with_timeout(container, "/bin/bash /tmp/my_eval.sh", timeout)
    InstanceLogger().get_logger().info(
        f'Running {test_file_name} runtime: {total_runtime:_.2f} seconds. \n\n[output]\n((((((((((\n{test_output}\n))))))))))\n')
    if timed_out:
        InstanceLogger().get_logger().error(
            f"Running {test_file_name} in {repo_path} with timeout error: {timeout} seconds exceeded. Aborting...")
        return "timeout"

    return test_output


# copied from swebench and slightly modified
def container_patch(container: Container, patch: str, repo_dir: str):
    patch_file = Path(os.path.join(TEMP_PATH, f"patch_{str(time.time()).replace('.', '_')}.diff"))
    patch_file.write_text(patch)
    copy_to_container(container, patch_file, Path("/tmp/patch.diff"))

    exit_code, stdout_str, stderr_str = container_run(
        container=container,
        cmd="patch --batch --fuzz=5 -p1 -i /tmp/patch.diff",
        cwd=repo_dir
    )
    if exit_code != 0:
        InstanceLogger().get_logger().error(f"Failed to patch in {repo_dir}: \n{stderr_str}. Aborting...")
        raise RuntimeError(f"Failed to patch in {repo_dir}: \n{stderr_str}")
    else:
        InstanceLogger().get_logger().info(f"Successfully patching in {repo_dir}")


# copied from swebench
def copy_to_container(container: Container, src: Path, dst: Path):
    """
    Copy a file from local to a docker container

    Args:
        container (Container): Docker container to copy to
        src (Path): Source file path
        dst (Path): Destination file path in the container
    """
    # Check if destination path is valid
    if os.path.dirname(dst) == "":
        raise ValueError(
            f"Destination path parent directory cannot be empty!, dst: {dst}"
        )

    # temporary tar file
    time_tag = str(time.time())
    tar_path = src.with_suffix(f".{time_tag}.tar")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(src, arcname=dst.name)

    # get bytes for put_archive cmd
    with open(tar_path, "rb") as tar_file:
        data = tar_file.read()

    # Make directory if necessary
    container.exec_run(f"mkdir -p {dst.parent}")

    # Send tar file to container and extract
    container.put_archive(os.path.dirname(dst), data)
    container.exec_run(f"tar -xf {dst}.tar -C {dst.parent}")

    # clean up in locally and in container
    tar_path.unlink()
    container.exec_run(f"rm {dst}.tar")


def copy_from_container(container: Container, src: Path, dst: Path):
    """
    Copy a file from a Docker container to local machine using streaming.

    Args:
        container (Container): Docker container to copy from
        src (Path): Source file path inside the container
        dst (Path): Destination file path on the local machine
    """
    # Check if the source path exists in the container
    exec_result = container.exec_run(f"test -e {src}")
    if exec_result.exit_code != 0:
        InstanceLogger().get_logger().error(f"Source path does not exist in the container: {src}")
        return

    # 避免多进程冲突
    new_src = src.with_suffix(f".{str(time.time())}")
    container.exec_run(f"cp {src} {new_src}")
    src = new_src

    # Get the file as a tar archive from the container
    bits, stat = container.get_archive(str(src))

    # Ensure the destination directory exists
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Use a BytesIO buffer to handle streaming content
    buf = BytesIO()

    # Write the tar data to the buffer in chunks
    for chunk in bits:
        buf.write(chunk)

    # Move the pointer to the beginning of the buffer for extraction
    buf.seek(0)

    # Open the tar file from the buffer
    try:
        with tarfile.open(fileobj=buf, mode='r') as tar:
            # Extract the file into the destination directory
            tar.extractall(path=dst.parent)

            # Get the name of the extracted file (from tar content)
            extracted_file_name = tar.getnames()[0]

            # Rename the file to match the desired destination file name
            extracted_file_path = dst.parent / extracted_file_name
            if extracted_file_path != dst:
                extracted_file_path.rename(dst)
    except tarfile.ReadError as e:
        InstanceLogger().get_logger().error(f"Error reading tar file: {e}")
        return

    InstanceLogger().get_logger().info(f"File {src} copied successfully to {dst}")


# copied from swebench
def exec_run_with_timeout(container: Container, cmd, timeout: int | None = 60):
    """
    Run a command in a container with a timeout.

    Args:
        container (docker.Container): Container to run the command in.
        cmd (str): Command to run.
        timeout (int): Timeout in seconds.
    """
    InstanceLogger().get_logger().info(f"Running \"{cmd}\" in the container with timeout {timeout}. ")
    # Local variables to store the result of executing the command
    exec_result = b''
    exec_id = None
    timed_out = False

    # Wrapper function to run the command
    def run_command():
        nonlocal exec_result, exec_id
        try:
            exec_id = container.client.api.exec_create(container.id, cmd)["Id"]
            exec_stream = container.client.api.exec_start(exec_id, stream=True)
            for chunk in exec_stream:
                exec_result += chunk
        except:
            InstanceLogger().get_logger().error(f"Exception thrown in running \"{cmd}\": \n{traceback.format_exc()}\n")

    # Start the command in a separate thread
    thread = threading.Thread(target=run_command)
    start_time = time.time()
    thread.start()
    thread.join(timeout)

    # If the thread is still alive, the command timed out
    if thread.is_alive():
        timed_out = True
        container_run(container, 'bash -c "ps -aux | grep testbed | awk \'{print $2}\' | xargs kill -TERM"')
        time.sleep(120)
        container_run(container, 'bash -c "ps -aux | grep testbed | awk \'{print $2}\' | xargs kill -KILL"')

    end_time = time.time()
    return exec_result.decode(), timed_out, end_time - start_time
