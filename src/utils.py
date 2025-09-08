import pprint
import subprocess
import sys
import tokenize
import traceback
from io import BytesIO
from src.instance_logger import InstanceLogger
from src.parser import TreeSitterClient


def subprocess_run(cmd: list, cwd: str = None):
    cmd = ' '.join(cmd)
    InstanceLogger().get_logger().info(f"Running {cmd}.")
    if cwd:
        ret = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True)
    else:
        ret = subprocess.run(cmd, shell=True, capture_output=True)
    InstanceLogger().get_logger().info(
        f"Return code: {ret.returncode}\n Stdout: \n{ret.stdout.decode('utf-8')}\n Stderr: \n{ret.stderr.decode('utf-8')}")
    return ret.stdout


def subprocess_run_stdout(cmd: list, cwd: str = None):
    cmd = ' '.join(cmd)
    InstanceLogger().get_logger().info(f"Running {cmd}.")
    process = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=sys.stdout,
        stderr=sys.stderr
    )

    return_code = process.wait()
    InstanceLogger().get_logger().info(f"Subprocess finished with return code: {return_code}")
    return return_code


def get_python_tokens(python_code: str):
    try:
        python_code = TreeSitterClient().remove_comments(python_code)
        tokens = tokenize.tokenize(BytesIO(python_code.encode('utf-8')).readline)
    except:
        InstanceLogger().get_logger().error(f"tokenize.tokenize() failed to parse the following file: \n\n{traceback.format_exc()}\n{python_code}\n\n")
        tokens = []
    filtered_tokens = [
        (token.type, token.string, token.start, token.end, token.line)
        for token in tokens
        if token.type not in {tokenize.ENCODING, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                              tokenize.ENDMARKER}
        and token.string.strip()
    ]
    return [t[1] for t in filtered_tokens]
