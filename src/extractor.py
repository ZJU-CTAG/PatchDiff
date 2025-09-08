import json
import os
import pprint
import re
import time
import traceback
from io import StringIO
from pathlib import Path
from docker.models.containers import Container
from unidiff import PatchSet, UnidiffParseError
from collections import defaultdict
from src.config import TEMP_PATH, RUNALL_CACHE_PATH
from src.docker_helper import container_ls, container_cat, container_run_test, container_run, container_create_text, \
    copy_from_container, container_list_all_relative, container_rm
from src.parser import TreeSitterClient
from src.swebench import get_logs_eval
from src.instance_logger import InstanceLogger


def get_relative(container: Container, file_path: str, repo_path: str):
    sub_dirs = container_ls(container, repo_path)
    target_file = file_path
    while target_file:
        first_level_dir = os.path.normpath(target_file).split(os.sep)[0]
        if first_level_dir in sub_dirs:
            return target_file
        remaining_path = target_file.split(os.sep)[1:]
        if not remaining_path:
            break
        target_file = os.path.join(*remaining_path)
    InstanceLogger().get_logger().error(f"Error when locating patched file {file_path}.")
    return None


def target_functions(container: Container, patched_repo_path: str, patch_content: str):
    diff_file = StringIO(patch_content)
    patch = PatchSet(diff_file)
    modified_lines = {}
    ret = dict()

    for patched_file in patch:
        patched_file_name = patched_file.path

        # only handle .py files
        if not patched_file_name.endswith(".py"):
            InstanceLogger().get_logger().info(f"Skipping non-python file {patched_file_name}")
            continue

        patched_path = get_relative(container, patched_file_name, patched_repo_path)
        if patched_path is None:
            continue
        InstanceLogger().get_logger().info(f"Modified file {patched_path} in {patched_repo_path}")

        modified_lines[patched_path] = set()
        for hunk in patched_file:
            source_line = hunk.source_start
            target_line = hunk.target_start

            for line in hunk:
                if line.is_added:
                    if line.value.strip():
                        modified_lines[patched_path].add(target_line)
                    target_line += 1
                elif line.is_removed:
                    if line.value.strip():
                        # the line in the patched repo (target_line)
                        modified_lines[patched_path].add(target_line)
                    source_line += 1
                elif line.is_context:
                    source_line += 1
                    target_line += 1
        absolute_patched_path = os.path.join(str(patched_repo_path), str(patched_path))
        file_contents = container_cat(container, absolute_patched_path)
        ret[patched_path] = TreeSitterClient.get_functions_by_l(file_contents,
                                                                             modified_lines[patched_path])
    InstanceLogger().get_logger().info(f"Patch with its modified functions: \n[patch]\n\n{patch_content}\n\n"
                                       f"[modified functions]\n\n{pprint.pformat(ret)}\n")
    return ret


def merge_dict_set(dict1: dict, dict2: dict):
    ret = defaultdict(set)
    merged_keys = set(dict1.keys()) | set(dict2.keys())
    for key in merged_keys:
        ret[key] |= set(dict1.get(key, set()))
        ret[key] |= set(dict2.get(key, set()))
    return ret


def merge_nested_dict(dict1: dict, dict2: dict) -> defaultdict:
    result = defaultdict(lambda: defaultdict(set))
    merged_keys = set(dict1.keys()) | set(dict2.keys())

    for key in merged_keys:
        if key in dict1 and key in dict2:
            # Merge the nested dictionaries
            result[key] = merge_dict_set(dict1[key], dict2[key])
        elif key in dict1:
            result[key] = defaultdict(set, dict1[key])  # Preserve the structure
        else:
            result[key] = defaultdict(set, dict2[key])

    return result


def fix_short_hunk_patch(patch_content: str, retry: int = 0):
    diff_file = StringIO(patch_content)
    try:
        PatchSet(diff_file)
    except UnidiffParseError as e:
        if retry >= 3:
            InstanceLogger().get_logger().error(
                f"Failed to repair patch: {e}. \n[Patch Contents]\n\n{patch_content}\n\n")
            raise e
        else:
            patch_content += "\n "
            return fix_short_hunk_patch(patch_content, retry + 1)
    return patch_content


def get_modified_files(patch_content: str):
    ret = set()
    diff_file = StringIO(patch_content)
    patch = PatchSet(diff_file)
    for patched_file in patch:
        patched_file_name = patched_file.path
        ret.add(patched_file_name)
    return ret


def target_functions_in_base(container: Container, modified_functions: dict, base_dir: str = "/testbed"):
    ret = dict()

    InstanceLogger().get_logger().info(
        f"Retrieving targeting functions in base repo: \n{pprint.pformat(modified_functions)}\n")
    for relative_file_path, functions in modified_functions.items():
        absolute_file_path = os.path.join(base_dir, relative_file_path)
        file_contents = container_cat(container, absolute_file_path)

        handled = set()
        for function_name in functions:
            # filter redundant funcs due to merging modified functions from oracle and model patch
            if function_name in handled:
                continue
            handled.add(function_name)

            function_node = TreeSitterClient().get_function_node_by_name(file_contents, function_name)
            if function_node is None:
                InstanceLogger().get_logger().warning(
                    f"Function {function_name} not found in {absolute_file_path}: \n{file_contents}\n")
            else:
                function_contents = TreeSitterClient().retrieve_string_node_lines(file_contents, function_node)
                function_name_with_file = f"{relative_file_path}::{function_name}"
                ret[function_name_with_file] = function_contents
    return ret


def retrieve_test_results(test_output: str, repo: str, new_test: bool = False):
    if new_test and repo == "sympy/sympy":
        repo = "matplotlib/matplotlib"
    status_map = get_logs_eval(test_output, repo)
    InstanceLogger().get_logger().info(f"Resulting status map: \n\n{pprint.pformat(status_map)}\n\n")
    passed = {k for k, v in status_map.items() if v == "PASSED"}
    failed = {k for k, v in status_map.items() if v in ["FAILED", "ERROR"]}

    return passed, failed


stacktrace_logger = """
import sys
def trace_calls(frame, event, arg):
    if event == 'call' or event == 'return':
        func_name = frame.f_code.co_name
        filename = frame.f_globals['__file__'] if '__file__' in frame.f_globals else ""
        lineno = frame.f_lineno
        if str(filename).startswith("{}"):
            with open("{}", 'a') as log_file:
                log_file.write(f"Event: {{event}}, Function: {{func_name}}, File: {{filename}}, Line: {{lineno}}\\n")
    return trace_calls
sys.settrace(trace_calls)

"""

# stacktrace_logger_setup = """
# def log_call_trace(lineno, funcname):
#     def decorator(func):
#         import functools
#         import traceback
#         @functools.wraps(func)
#         def wrapper_calltrace_swebench(*args, **kwargs):
#             stack_trace = ''.join(traceback.format_stack())
#             log_file = '{}'
#             with open(log_file, 'a') as f:
#                 f.write(stack_trace + f"  File \\"{}\\", line {{lineno}}, in {{funcname}}" + "\\n\\n\\n\\n")
#             return func(*args, **kwargs)
#         return wrapper_calltrace_swebench
#     return decorator
# """

stacktrace_logger_setup = """
stop_logging_call_trace = False
def log_call_trace(lineno, funcname):
    def decorator(func):
        import functools
        import traceback
        import os
        if isinstance(func, classmethod):
            original_func = func.__func__
        else:
            original_func = func
        @functools.wraps(original_func)
        def wrapper_calltrace_swebench(*args, **kwargs):
            global stop_logging_call_trace
            stack_trace = ''.join(traceback.format_stack())
            log_file = '{}'
            if not stop_logging_call_trace:
                with open(log_file, 'a') as f:
                    f.write(stack_trace + f"  File \\"{}\\", line {{lineno}}, in {{funcname}}" + "\\n\\n\\n\\n")
                if os.path.getsize(log_file) >= 5 * 1024 * 1024 * 1024:
                    stop_logging_call_trace = True
            return original_func(*args, **kwargs)
        if isinstance(func, classmethod):
            return classmethod(wrapper_calltrace_swebench)
        return wrapper_calltrace_swebench
    return decorator
"""

import_logger_setup = """
import sys
import importlib
covered_files = set()
for module in sys.modules.values():
    try:
        if hasattr(module, '__file__') and module.__file__:
            covered_files.add(module.__file__)
            with open('{}', 'a') as f:
                f.write(module.__file__ + '\\n')
    except Exception:
        pass
class CoverageFinder:
    def find_spec(self, fullname, path, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and fullname not in covered_files:
            covered_files.add(spec.origin)
            with open('{}', 'a') as f:
                f.write(str(spec.origin) + '\\n')
        return spec
sys.meta_path.insert(0, CoverageFinder())
"""

setup_lines = len(stacktrace_logger_setup.splitlines())
import_setup_lines = len(import_logger_setup.splitlines())

stacktrace_logger_decorator = "@log_call_trace({}, \"{}\")\n"


def run_tests_for_stacktrace(container: Container, agent_name: str, repo: str, version: str, repo_path: str, modified_functions: dict,
                             test_files: list[str], timeout: int, runall: bool, instance_id: str, new_test: bool = False, cache_runall: bool = True):
    if runall and cache_runall:
        cache_file = os.path.join(RUNALL_CACHE_PATH, f"{agent_name}::{instance_id}::{repo_path[1:]}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as cache_f:
                    cached_contents = json.load(cache_f)
                stacktraces = cached_contents['stacktraces']
                triggered_files = cached_contents['triggered_files']
                test_output = cached_contents['test_output']
                InstanceLogger().get_logger().info(f"Loading cached stacktraces from {cache_file}")
                return stacktraces, set(triggered_files), test_output
            except:
                os.remove(cache_file)
                InstanceLogger().get_logger().error(f"Failed to load {cache_file}. Rerun runall: \n{traceback.format_exc()}\n")

    modified_files_original = dict()
    modified_files_logged = dict()
    def parse_stacktrace_log(log: str):
        ret_trace = []

        traces = log.split(sep="\n\n\n\n")
        for trace in traces:
            trace_items = [t.strip() for t in trace.splitlines() if t.strip()]
            if not trace_items:
                continue
            trace_list = []
            for list_idx, trace_item in enumerate(trace_items):
                pattern = r'File "([^"]+)", line (\d+), in (\w+)'
                match = re.match(pattern, trace_item)
                if not match:
                    continue
                file_path = str(match.group(1))
                line_number = int(match.group(2))   # starts from 1; lineno in logged files: could be biased!
                func_name = str(match.group(3))
                context = None
                if list_idx + 1 < len(trace_items) and trace_items[list_idx+1].strip() and \
                    not trace_items[list_idx+1].strip().startswith("File"):
                    context = trace_items[list_idx+1].strip()

                if func_name == "wrapper_calltrace_swebench":
                    continue

                # unbias line_number
                if file_path.startswith(repo_path) and file_path[len(repo_path) + 1:] in test_files:
                    line_number -= import_setup_lines
                elif context is not None and file_path[len(repo_path) + 1:] in modified_functions.keys():
                    if file_path not in modified_files_logged or file_path not in modified_files_original:
                        context = None
                        InstanceLogger().get_logger().warning(f"File {file_path} not found, something went wrong.")
                    else:
                        file_contents_logged = modified_files_logged[file_path]
                        file_contents_original = modified_files_original[file_path]
                        decorator_lines = len([s for i, s in enumerate(file_contents_logged.splitlines()) if i < line_number - 1 and s.strip().startswith("@log_call_trace(")])
                        line_number -= decorator_lines
                        line_number -= setup_lines

                        # check if the line_number is correct now
                        context_retrieved = file_contents_original.splitlines()[line_number - 1].strip()
                        if context_retrieved != context:
                            InstanceLogger().get_logger().error(f"line_number {line_number} ({line_number + decorator_lines + setup_lines}-{decorator_lines}-{setup_lines}) and context not match: \n\n{context_retrieved}\n\n{context}\n\n{file_path}\n\n")

                trace_list.append((file_path, line_number, func_name, context))
            ret_trace.append(trace_list)
        return ret_trace

    for modified_file, modified_func_list in modified_functions.items():
        modified_file_absolute = os.path.join(repo_path, modified_file)
        modified_file_base = os.path.basename(modified_file)

        modified_file_content = container_cat(container, modified_file_absolute)
        modified_files_original[modified_file_absolute] = modified_file_content

        if not modified_file_content.strip():
            continue
        modified_file_lines = modified_file_content.splitlines(keepends=True)
        # InstanceLogger().get_logger().info(f"file {modified_file} before setting up logging: \n\n{modified_file_content}\n\n")

        for _, start_point, _ in modified_func_list:
            start_row, start_col = int(start_point.row), int(start_point.column)
            funcname = TreeSitterClient().get_function_fullname_by_l(modified_file_content, start_row + 1)
            idx = funcname.rfind(":")
            if idx != -1:
                funcname = funcname[idx + 1:]
            logger_decorator = stacktrace_logger_decorator.format(start_row + 1 + setup_lines, funcname)
            if modified_file_lines[start_row].strip().startswith("@property"):
                modified_file_lines[start_row] = modified_file_lines[start_row] + modified_file_lines[start_row][:start_col] + logger_decorator
            else:
                modified_file_lines[start_row] = modified_file_lines[start_row][:start_col] + logger_decorator + modified_file_lines[start_row]

        setup_loc = next(
            (len(modified_file_lines) - 1 - i for i, s in enumerate(reversed(modified_file_lines)) if
             s.startswith("from __future__ import")),
            -1
        )
        if setup_loc == -1:
            modified_file_lines[0] = stacktrace_logger_setup.format(f"/{modified_file_base}.log", modified_file_absolute) + modified_file_lines[0]
        else:
            modified_file_lines[setup_loc] += stacktrace_logger_setup.format(f"/{modified_file_base}.log", modified_file_absolute)
        new_modified_file_content = "".join(modified_file_lines)
        # InstanceLogger().get_logger().info(f"file {modified_file} after setting up logging: \n\n{new_modified_file_content}\n\n")
        modified_files_logged[modified_file_absolute] = new_modified_file_content

        container_run(container, f"mv {modified_file_absolute} {modified_file_absolute}.bk")
        container_create_text(
            container=container,
            text=new_modified_file_content,
            target_path=modified_file_absolute,
            tmp_path=os.path.join(TEMP_PATH, f"{modified_file_base}_{str(time.time()).replace('.', '_')}")
        )

    # run tests
    triggered_files = set()
    test_output = dict()
    if runall:
        all_test_files = list(set(get_test_files(container, repo_path)) - set(test_files))
        test_files = test_files + all_test_files
    for test_file_relative in test_files:
        test_file_absolute = os.path.join(repo_path, test_file_relative)
        test_file_base = os.path.basename(test_file_relative)
        test_file_content = container_cat(container, test_file_absolute)
        if not test_file_content.strip():
            continue

        test_file_lines = test_file_content.splitlines(keepends=True)
        import_logger_setup_contents = import_logger_setup.format("/import_files.log", "/import_files.log")
        setup_loc = next(
            (len(test_file_lines) - 1 - i for i, s in enumerate(reversed(test_file_lines)) if
             s.startswith("from __future__ import")),
            -1
        )
        if setup_loc == -1:
            test_file_lines[0] = import_logger_setup_contents + test_file_lines[0]
        else:
            test_file_lines[setup_loc] += import_logger_setup_contents
        test_file_content = "".join(test_file_lines)
        # InstanceLogger().get_logger().info(f"file {test_file_absolute} after setting up logging: \n\n{test_file_content}\n\n")

        container_run(container, f"mv {test_file_absolute} {test_file_absolute}.bk")
        container_create_text(
            container=container,
            text=test_file_content,
            target_path=test_file_absolute,
            tmp_path=os.path.join(TEMP_PATH, f"{test_file_base}_{str(time.time()).replace('.', '_')}")
        )

        output_str = container_run_test(
            container=container,
            test_file_name=test_file_relative,
            repo_path=repo_path,
            gen_test_file="",
            test_path_relative="",
            repo=repo,
            version=version,
            timeout=timeout,
            new_test=new_test
        )
        test_output[test_file_relative] = output_str

        container_run(container, f"mv {test_file_absolute}.bk {test_file_absolute}")
        target_path = Path(os.path.join(TEMP_PATH, f"import_{test_file_base}_{instance_id}_{str(time.time()).replace('.', '_')}.log"))
        try:
            copy_from_container(container, Path("/import_files.log"), target_path)
            log_content = target_path.read_text(encoding="utf-8")
            # InstanceLogger().get_logger().info(f"Log content for triggered files: \n\n{log_content}\n\n")
            triggered_files.update(set([s[len(repo_path) + 1:] for s in log_content.splitlines(keepends=False) if s.startswith(repo_path)]))
        except:
            InstanceLogger().get_logger().error(traceback.format_exc())
            InstanceLogger().get_logger().error(f"Error when retrieving triggered files for test {test_file_relative}. Skipping...")
        container_rm(container, "/import_files.log")

    stacktraces = []
    for modified_file, modified_func_list in modified_functions.items():
        modified_file_absolute = os.path.join(repo_path, modified_file)
        modified_file_base = os.path.basename(modified_file)
        container_run(container, f"mv {modified_file_absolute}.bk {modified_file_absolute}")

        target_path = Path(os.path.join(TEMP_PATH, f"{modified_file_base}_{instance_id}_{str(time.time()).replace('.', '_')}.log"))
        try:
            copy_from_container(container, Path(f"/{modified_file_base}.log"), target_path)
            log_content = target_path.read_text(encoding="utf-8")
            # InstanceLogger().get_logger().info(f"Log content for file {modified_file}: \n\n{log_content}\n\n")
            stacktraces.extend(parse_stacktrace_log(log_content))
        except:
            InstanceLogger().get_logger().error(traceback.format_exc())
            InstanceLogger().get_logger().error(f"Error when retrieving stack trace for file {modified_file}. Skipping...")
        container_rm(container, f"/{modified_file_base}.log")

    # InstanceLogger().get_logger().info(f"Calltrace from {repo_path}: \n\n{pprint.pformat(ret, indent=4)}\n\n")
    InstanceLogger().get_logger().info(f"Triggered files: \n\n{pprint.pformat(triggered_files)}\n\n")

    if runall and cache_runall:
        cache_file = os.path.join(RUNALL_CACHE_PATH, f"{agent_name}::{instance_id}::{repo_path[1:]}.json")
        with open(cache_file, 'w', encoding='utf-8') as cache_f:
            cached_contents = {
                "stacktraces": stacktraces,
                "triggered_files": list(triggered_files),
                "test_output": test_output,
            }
            json.dump(cached_contents, cache_f, indent=4)
            InstanceLogger().get_logger().info(f"Dumping cached stacktraces from {cache_file}")
    return stacktraces, triggered_files, test_output


# 根据 public API 进行聚类
def retrieve_public_apis(container: Container, stacktraces: list[list], repo_path: str):
    file_func_nodes = dict()
    public_api2test_func = defaultdict(lambda: defaultdict(set))
    public_api2relevant_funcs = defaultdict(set)
    public_api2example_trace = dict()
    function_name_dicts = dict()

    for stacktrace in stacktraces:
        # InstanceLogger().get_logger().info(f"stacktrace:\n{pprint.pformat(stacktrace)}")
        index = len(stacktrace) - 1 - next((i for i, s in enumerate(reversed(stacktrace)) if is_test_file(s[0])), -1)
        if index == len(stacktrace):
            # no test file found
            continue

        target_test_file = stacktrace[index][0]
        new_index = next((i for i, s in enumerate(stacktrace) if s[0] == target_test_file), -1)
        if new_index != -1:
            index = new_index
        stacktrace = [(s[0][len(repo_path) + 1:], s[1], s[2], s[3]) for s in stacktrace[index:] if s[0].startswith(repo_path)]

        if len(stacktrace) < 2:
            continue
        stacktrace_dict = dict()

        example_trace = ""
        first_non_test = True
        last_test = None
        relevant_funcs = set()

        for idx, call in enumerate(stacktrace):
            file_path_relative = call[0]
            file_path_absolute = os.path.join(repo_path, file_path_relative)
            call_lineno = call[1]
            func_name = call[2]
            context = call[3]

            if file_path_absolute not in file_func_nodes:
                file_contents = container_cat(container, os.path.join(repo_path, file_path_absolute))
                root_node = TreeSitterClient().parse(file_contents.encode("utf-8")).root_node
                functions_nodes = TreeSitterClient().get_function_nodes(root_node)
                file_func_nodes[file_path_absolute] = (functions_nodes, file_contents)

            functions_nodes, file_contents = file_func_nodes[file_path_absolute]

            if file_path_absolute not in function_name_dicts:
                function_namedict = defaultdict(set)
                for func_node in functions_nodes:
                    func_name = TreeSitterClient().get_field("name", func_node, file_contents)
                    if func_name:
                        function_namedict[func_name].add(func_node)
                function_name_dicts[file_path_absolute] = function_namedict

            full_name = TreeSitterClient().closest_func_by_name(file_contents, call_lineno, func_name, function_name_dicts[file_path_absolute])
            example_trace += f"File {file_path_relative}, line {call_lineno}, in {full_name}\n"
            if context is not None:
                example_trace += f"{context}\n"
            if is_test_file(file_path_relative):
                last_test = call
            if idx == 0:
                # test func
                stacktrace_dict["test_func"] = (file_path_relative, full_name, call_lineno, context)
            elif first_non_test and not is_test_file(file_path_relative):
                first_non_test = False
                # public API
                stacktrace_dict["public_api"] = (file_path_relative, full_name)
            else:
                relevant_funcs.add((file_path_relative, full_name))
        if "public_api" not in stacktrace_dict or "test_func" not in stacktrace_dict or last_test is None or \
                stacktrace_dict["public_api"][1] == "" or stacktrace_dict["test_func"][1] == "":
            continue
        public_api2test_func[stacktrace_dict["public_api"]][stacktrace_dict["test_func"][:2]].add((last_test[1], last_test[3]))

        relevant_funcs_len_old = len(public_api2relevant_funcs[stacktrace_dict["public_api"]])
        relevant_funcs = relevant_funcs - {stacktrace_dict["test_func"], stacktrace_dict["public_api"]}
        if relevant_funcs_len_old == 0 or relevant_funcs_len_old > len(relevant_funcs):
            public_api2relevant_funcs[stacktrace_dict["public_api"]] = relevant_funcs
            public_api2example_trace[stacktrace_dict["public_api"]] = example_trace

    return public_api2test_func, public_api2relevant_funcs, public_api2example_trace


def is_test_file(file_path: str):
    # must be a python file
    if not file_path.endswith(".py"):
        return False
    if os.path.basename(file_path) in ["__init__.py"]:
        return False

    # for psf__requests
    if os.path.basename(file_path) in ["test_requests.py"]:
        return True

    # must be a test file
    path_parts = list(Path(file_path).parts)
    return any((s in ["tests", "testing", "pytest.py"]) for s in path_parts)


def get_test_files(container: Container, repo_path: str):
    files_all = container_list_all_relative(container, repo_path)
    ret = [f for f in files_all if is_test_file(f)]
    InstanceLogger().get_logger().info(f"Running get_test_files in {repo_path}: \n\n{pprint.pformat(ret, indent=4)}\n\n")
    return ret


def slim_files(container: Container,  modified_functions: dict, interesting_funcs: set, container_repo: str, public_api: tuple, callsites: dict = None):
    # TODO: check this further: modified_functions - relative file path, func name with class, line start from 0
    # TODO: check this further: interesting_tests - relative file path, func name only
    InstanceLogger().get_logger().info(f"Modified funcs: \n\n{pprint.pformat(modified_functions)}\n\n")
    InstanceLogger().get_logger().info(f"Interesting funcs: \n\n{pprint.pformat(interesting_funcs)}\n\n")
    ret = dict()

    def remove_lines(content: str, removable_lines_set: set):
        lines = content.splitlines(keepends=True)
        file_lines_removed = [l for i, l in enumerate(lines) if i not in removable_lines_set]
        return "".join(file_lines_removed)

    # add patch modified functions to the interesting funcs to reserve them
    interesting_funcs.update(set((file, func) for file, funcs in modified_functions.items() for func in funcs))

    interesting_files = defaultdict(set)
    for file, func in interesting_funcs:
        interesting_files[file].add(func)
    for file_path_relative in interesting_files.keys():
        interesting_func_names = set(interesting_files[file_path_relative])
        file_path_absolute = os.path.join(container_repo, file_path_relative)
        file_content = container_cat(container, file_path_absolute)

        interesting_classes = set()
        for func_name in interesting_func_names:
            if ":" in func_name:
                func_classes = func_name[:func_name.find(":")]
                interesting_classes |= set(func_classes.split("."))

        # filter by classes
        parsed_tree = TreeSitterClient().parse(file_content.encode("utf-8"))
        outer_class_nodes = TreeSitterClient().get_outer_class_nodes(parsed_tree.root_node)
        removable_lines = set()
        for outer_class_node in outer_class_nodes:
            start_line = outer_class_node.start_point[0] + 1  # start from 1
            end_line = outer_class_node.end_point[0] + 1  # start from 1, inclusive
            class_name = TreeSitterClient().get_field("name", outer_class_node, file_content)
            if not(class_name != "" and class_name in interesting_classes):
                removable_lines |= set(range(start_line - 1, end_line - 1 + 1))  # start from 0 for easy removing

        # filter by functions
        outer_functions = TreeSitterClient().get_function_nodes(parsed_tree.root_node)
        for func_node in outer_functions:
            start_line = func_node.start_point[0] + 1  # start from 1
            end_line = func_node.end_point[0] + 1  # start from 1, inclusive
            func_full_name = TreeSitterClient().get_function_fullname_by_l(file_content, start_line)
            sub_funcs = TreeSitterClient().get_sub_funcs(file_content, func_node)
            if not(func_full_name and func_full_name in interesting_func_names) and not(sub_funcs & interesting_func_names):
                removable_lines |= set(range(start_line - 1, end_line - 1 + 1))


        # annotate callsites
        if callsites is not None:
            file_content_lines = file_content.splitlines(keepends=False)
            for file_path_r, test_func_n in callsites.keys():
                if file_path_r == file_path_relative:
                    callsite_set = callsites[(file_path_r, test_func_n)]
                    for lineno, context in callsite_set:
                        # if not file_content_lines[lineno - 1].endswith(f" # calling {public_api[1]}"):
                        if context is not None and 0 <= lineno - 1 < len(file_content_lines) and file_content_lines[lineno - 1].strip() == context.strip():
                            file_content_lines[lineno - 1] += f" # calling {public_api[1]}"
            file_content = "\n".join(file_content_lines)

        file_content = remove_lines(file_content, removable_lines)

        # remove empty lines
        file_lines = file_content.splitlines(keepends=True)
        file_lines = [line for line in file_lines if line.strip()]
        file_content = "".join(file_lines)
        ret[file_path_relative] = file_content
    return ret


def slice_patch(patch: str, triggered_modified_files: set):
    modified_files = get_modified_files(patch)
    InstanceLogger().get_logger().info(f"slice_patch: [modified_files]\n\n{pprint.pformat(modified_files, indent=4)}\n\n")
    InstanceLogger().get_logger().info(f"slice_patch: [triggered_modified_files]\n\n{pprint.pformat(triggered_modified_files, indent=4)}\n\n")

    patch_set = PatchSet.from_string(patch)
    filtered_patch = []
    all_files = set()
    triggered_files = set()
    for patch_file in patch_set:
        all_files.add(patch_file.path)
        if patch_file.path in triggered_modified_files:
            triggered_files.add(patch_file.path)
            filtered_patch.append(str(patch_file))

    if all_files != triggered_files:
        InstanceLogger().get_logger().info(f"slice_patch: model patch modifies irrelevant files: \n{pprint.pformat(all_files-triggered_files)}\n")

    if filtered_patch:
        sliced_model_patch = '\n'.join(filtered_patch)
        InstanceLogger().get_logger().info(f"slice_patch: [sliced_model_patch]\n\n{sliced_model_patch}\n\n")
        return sliced_model_patch
    InstanceLogger().get_logger().warning(f"Slicing returns empty patch set. Reverting...")
    return patch


def limit_test_files(slimmed_test_files: dict[str, str], trace_model: str|None, trace_oracle: str|None, limit: int = 3):
    selected_files = set()
    short_files = sorted(list(slimmed_test_files.keys()), key=lambda f: len(slimmed_test_files[f]))[:limit]

    def add_trace_test(trace: str|None):
        if trace is not None and trace.strip():
            first_call = trace.strip().splitlines()[0]
            pattern = r'File "([^"]+)", line (\d+), in (\w+)'
            match = re.match(pattern, first_call)
            if match:
                selected_files.add(str(match.group(1)))
    add_trace_test(trace_model)
    add_trace_test(trace_oracle)

    while len(short_files) and len(selected_files) < limit:
        selected_files.add(short_files.pop(0))
    return {file: contents for file, contents in slimmed_test_files.items() if file in selected_files}


def get_name_diff_test(differential_tests_raw: list, gen_test_file: str):
    def parse_dt(dt_raw: str):
        if "(" in dt_raw:
            dt_raw = dt_raw[:dt_raw.find("(")].strip()
        if "::" in dt_raw:
            dt_raw = dt_raw[dt_raw.rfind("::") + len("::"):].strip()
        if "[" in dt_raw:
            dt_raw = dt_raw[:dt_raw.find("[")].strip()
        return dt_raw

    ret = dict()
    root_node = TreeSitterClient().parse(gen_test_file.encode("utf-8")).root_node
    function_nodes = TreeSitterClient().get_function_nodes(root_node)

    for func_node in function_nodes:
        func_name = TreeSitterClient().get_field("name", func_node, gen_test_file)
        func_content = TreeSitterClient().retrieve_string_node(gen_test_file, func_node)
        if not func_name.strip():
            continue

        found_dt = set()
        for test_raw in differential_tests_raw:
            dt = parse_dt(test_raw)
            if dt == func_name or dt not in func_name and dt in func_content:
                found_dt.add(test_raw)
        if found_dt:
            differential_tests_raw = list(set(differential_tests_raw) - found_dt)
            for test_raw in found_dt:
                ret[test_raw] = func_name
    if len(differential_tests_raw):
        InstanceLogger().get_logger().error(f"Some differential tests are not found in the test file: \n\n{differential_tests_raw}\n\n{gen_test_file}\n\n", "!")
    return ret

def get_interesting_diff_tests(gen_test_file: str, differential_tests_raw: list, test_func2public_apis: dict, public_apis_all: set):
    # no public apis at all
    if len(public_apis_all) == 0 or len(public_apis_all) == 1 and list(public_apis_all)[0] == ("", ""):
        return dict()

    ret = dict()
    diff_raw2func_name = get_name_diff_test(differential_tests_raw, gen_test_file)
    func_name2public_apis = dict()
    for (_, test_func_name), public_apis in test_func2public_apis.items():
        if ":" in test_func_name:
            test_func_name = test_func_name.split(":")[-1]
        func_name2public_apis[test_func_name] = public_apis


    public_apis_func_total = set.union(*test_func2public_apis.values()) if test_func2public_apis else set()
    for test_raw in differential_tests_raw:
        if test_raw not in diff_raw2func_name:
            continue
        func_name = diff_raw2func_name[test_raw]
        public_apis_func = func_name2public_apis.get(func_name, set())

        if len(public_apis_func) == 0:
            public_apis_func = public_apis_func_total

        if len(public_apis_func) != 0 and len(public_apis_func - public_apis_all) == 0:
            ret[test_raw] = list(public_apis_func)

    return ret
