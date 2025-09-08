import argparse
import json
import os
import pprint
import random
import shutil
import time
import traceback
import docker
import numpy as np
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from docker.models.containers import Container
from concurrent.futures import ProcessPoolExecutor, as_completed
from src.benchmark import load_swebench_dict
from src.config import LOGGING, SWEBENCH_REPO, GEN_TESTS, TEMP_PATH, OPENAI_API_KEY, TOOL_RESULTS
from src.docker_helper import find_image_instance, create_container, container_run, container_patch, \
    exec_run_with_timeout, container_cat, container_create_text, copy_from_container, container_ls, \
    container_rm, container_run_test
from src.extractor import target_functions, target_functions_in_base, get_modified_files, \
    fix_short_hunk_patch, \
    retrieve_test_results, merge_dict_set, run_tests_for_stacktrace, retrieve_public_apis, \
    slim_files, merge_nested_dict, slice_patch, is_test_file, limit_test_files, get_interesting_diff_tests
from src.llm import get_system, retrieve_gen, gpt_repair, get_response, get_user, get_user_old
from src.utils import subprocess_run_stdout, get_python_tokens
from src.instance_logger import InstanceLogger



@dataclass
class DiffSwe:
    agent_name: str
    instance_id: str
    base_commit: str
    oracle_patch: str
    model_patch: str
    test_patch: str
    problem_statement: str
    hints: str
    version: str
    repo: str
    preserve: bool
    cache_runall: bool

    def __post_init__(self):
        self.results = []
        self.request = None
        self.container_oracle = None
        self.container_model = None
        self.client = None

    @staticmethod
    def prepare_working_directory(container, patch, dir_name, eval_scripts, timeout=1200):
        # copy and patch
        if os.path.basename(f"/{dir_name}") != "testbed":
            container_run(container, f"cp -r /testbed /{dir_name}")
        if patch is not None:
            container_patch(container, patch, f"/{dir_name}")

        # run eval script
        container_create_text(
            container=container,
            text=eval_scripts,
            target_path="/tmp/eval.sh",
            tmp_path=os.path.join(TEMP_PATH, f"eval_{str(time.time()).replace('.', '_')}.sh")
        )
        test_output, timed_out, total_runtime = exec_run_with_timeout(container, "/bin/bash /tmp/eval.sh", timeout)

        InstanceLogger().get_logger().info(
            f'Preparing {dir_name} runtime: {total_runtime:_.2f} seconds. \n\n[output]\n\n{test_output}')
        if timed_out:
            InstanceLogger().get_logger().error(
                f"Preparing {dir_name} runtime with timeout error: {timeout} seconds exceeded. Aborting...")
            raise Exception()

    def check_real_modification(self, modified_funcs_oracle: dict, modified_funcs_model: dict):
        modified_files_oracle = set(modified_funcs_oracle.keys())
        modified_files_model = set(modified_funcs_model.keys())
        modified_files = modified_files_oracle | modified_files_model

        for relative_file_path in modified_files:
            file_path_oracle = os.path.join("/testbed_oracle", relative_file_path)
            file_path_model = os.path.join("/testbed_model", relative_file_path)

            file_oracle = container_cat(self.container_oracle, file_path_oracle)
            file_model = container_cat(self.container_model, file_path_model)

            tokens_oracle = get_python_tokens(file_oracle)
            tokens_model = get_python_tokens(file_model)

            if not np.array_equal(tokens_oracle, tokens_model):
                return True

        return False

    def run_original_all(self, timeout: int, flaky_iterations: int = 20):
        self.prepare()
        ret = {
            "oracle_passed": set(),
            "oracle_failed": set(),
            "model_passed": set(),
            "model_failed": set()
        }
        try:
            # preparing
            eval_scripts_oracle = self.eval_scripts.replace("/testbed", "/testbed_oracle")
            self.prepare_working_directory(self.container_oracle, self.oracle_patch, "testbed_oracle",
                                           eval_scripts_oracle)

            eval_scripts_model = self.eval_scripts.replace("/testbed", "/testbed_model")
            self.prepare_working_directory(self.container_model, self.model_patch, "testbed_model", eval_scripts_model)

            modified_functions_oracle = target_functions(self.container_oracle, "/testbed_oracle", self.oracle_patch)
            modified_functions_model = target_functions(self.container_model, "/testbed_model", self.model_patch)
            test_modified_files = get_modified_files(self.test_patch)

            _, _, test_outputs_oracle = run_tests_for_stacktrace(
                container=self.container_oracle,
                agent_name=self.agent_name,
                repo=self.repo,
                version=self.version,
                repo_path="/testbed_oracle",
                modified_functions=modified_functions_oracle,
                test_files=list(test_modified_files),
                timeout=timeout,
                runall=True,
                instance_id=self.instance_id,
                new_test=False,
                cache_runall=self.cache_runall
            )
            for test_file_relative, test_output in test_outputs_oracle.items():
                passed_oracle, failed_oracle = retrieve_test_results(test_output, self.repo)
                ret["oracle_passed"] |= {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in passed_oracle}
                ret["oracle_failed"] |= {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in failed_oracle}

            _, _, test_outputs_model = run_tests_for_stacktrace(
                container=self.container_model,
                agent_name=self.agent_name,
                repo=self.repo,
                version=self.version,
                repo_path="/testbed_model",
                modified_functions=modified_functions_model,
                test_files=list(test_modified_files),
                timeout=timeout,
                runall=True,
                instance_id=self.instance_id,
                new_test=False,
                cache_runall=self.cache_runall
            )
            for test_file_relative, test_output in test_outputs_model.items():
                passed_model, failed_model = retrieve_test_results(test_output, self.repo)
                ret["model_passed"] |= {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in passed_model}
                ret["model_failed"] |= {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in failed_model}

            ret["oracle_passed"] = list(ret["oracle_passed"])
            ret["oracle_failed"] = list(ret["oracle_failed"])
            ret["model_passed"] = list(ret["model_passed"])
            ret["model_failed"] = list(ret["model_failed"])
            ret["oracle_pass_model_fail"] = []

            # filter out flaky differentiating tests!!!
            oracle_passed_model_failed = set(ret["oracle_passed"]) & set(ret["model_failed"])
            if len(oracle_passed_model_failed) > 0:
                InstanceLogger().get_logger().info(f"oracle_passed_model_failed: \n{pprint.pformat(oracle_passed_model_failed)}\n\n")
                oracle_passed_model_failed_dict = defaultdict(set)
                for test_name in oracle_passed_model_failed:
                    if ":" not in test_name:
                        continue
                    test_file_relative = test_name[:test_name.find(":")]
                    oracle_passed_model_failed_dict[test_file_relative].add(test_name)

                validated_overfitting_evidence = set()
                for test_file_relative, test_set in oracle_passed_model_failed_dict.items():
                    for _ in range(flaky_iterations):
                        if len(test_set) == 0:
                            break
                        output_str_oracle = container_run_test(
                            container=self.container_oracle,
                            test_file_name=test_file_relative,
                            repo_path="/testbed_oracle",
                            repo=self.repo,
                            version=self.version,
                            timeout=timeout,
                            new_test=False
                        )
                        passed_oracle, _ = retrieve_test_results(output_str_oracle, self.repo)
                        oracle_passed_set = {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in passed_oracle}
                        test_set &= oracle_passed_set

                    total_failed = set()
                    for _ in range(flaky_iterations):
                        if len(test_set) == 0:
                            break
                        output_str_model = container_run_test(
                            container=self.container_model,
                            test_file_name=test_file_relative,
                            repo_path="/testbed_model",
                            repo=self.repo,
                            version=self.version,
                            timeout=timeout,
                            new_test=False
                        )
                        _, failed_model = retrieve_test_results(output_str_model, self.repo)
                        model_failed_set = {(f"{test_file_relative}::{t}" if not t.startswith(test_file_relative) else t) for t in failed_model}
                        total_failed |= model_failed_set
                    test_set &= total_failed
                    validated_overfitting_evidence.update(test_set)

                InstanceLogger().get_logger().info(f"Final developer differentiating tests: \n{pprint.pformat(validated_overfitting_evidence)}\n\n")
                ret["oracle_pass_model_fail"] = list(validated_overfitting_evidence)
            return ret
        finally:
            self.clean_containers()

    def prepare(self, net_work_host: bool = False, install_pytest: bool = False):
        client = docker.from_env()
        self.client = client
        eval_result_path = os.path.join(SWEBENCH_REPO, "logs/run_evaluation/validate-gold/gold", self.instance_id)
        eval_scripts_path = os.path.join(eval_result_path, "eval.sh")

        # STEP 1: prepare image and collect eval scripts
        build_image_retry = 10
        while build_image_retry > 0:
            build_image_retry -= 1
            matched_image = find_image_instance(client, self.instance_id)
            if matched_image and os.path.isfile(eval_scripts_path):
                break
            InstanceLogger().get_logger().warning("SWE-Bench built image not found. Try to build one. ")
            if os.path.exists(eval_result_path):
                shutil.rmtree(eval_result_path)
            command = [
                "python", "-m", "swebench.harness.run_evaluation",
                "--predictions_path", "gold",
                "--max_workers", "1",
                "--instance_ids", self.instance_id,
                "--run_id", "validate-gold",
                "--dataset_name", "swebench",
                "--cache_level", "instance"  # reuse build instance image
            ]
            subprocess_run_stdout(command, SWEBENCH_REPO)
        matched_image = find_image_instance(client, self.instance_id)
        if not matched_image:
            InstanceLogger().get_logger().error(f"Failed to build image for {self.instance_id}! Aborting...")
            return None
        else:
            InstanceLogger().get_logger().info(f"Using SWE-Bench built image {matched_image}.")
            image_name = matched_image

        if not os.path.isfile(eval_scripts_path):
            InstanceLogger().get_logger().error(f"eval.sh not found in {eval_scripts_path}")
            return None
        with open(eval_scripts_path, "r") as eval_scripts_file:
            eval_scripts = eval_scripts_file.read()

            # do not reset test patch
            eval_script_lines = eval_scripts.splitlines(keepends=False)
            for i, line in enumerate(reversed(eval_script_lines)):
                if line.startswith("git checkout"):
                    eval_script_lines.pop(len(eval_script_lines) - 1 - i)
                    break

            # extract running eval.sh
            test_patch_end_l = len(eval_script_lines) - 2
            for i, line in enumerate(reversed(eval_script_lines)):
                if line.startswith("EOF_114329324912"):
                    test_patch_end_l = len(eval_script_lines) - 1 - i
                    break
            run_eval_sh = "\n".join(eval_script_lines[test_patch_end_l + 1:])
            eval_script_lines = eval_script_lines[:test_patch_end_l + 1]
            eval_scripts = "\n".join(eval_script_lines)

            # make sure to install pytest
            if self.repo == "sympy/sympy" or install_pytest:
                eval_scripts += "\npip install pytest"
            InstanceLogger().get_logger().info(f"Original eval script: \n{eval_scripts}\n")

        # STEP 2: run container
        container_oracle = create_container(client, image_name, net_work_host)
        container_model = create_container(client, image_name, net_work_host)

        self.container_oracle = container_oracle
        self.container_model = container_model
        self.eval_scripts = eval_scripts
        self.run_eval_sh = run_eval_sh

    def clean_containers(self):
        def clean(container: Container):
            if container:
                try:
                    InstanceLogger().get_logger().info(f"Attempting to remove container {container.name}...")
                    container.remove(force=True)
                    InstanceLogger().get_logger().info(f"Container {container.name} removed.")
                except Exception as e:
                    InstanceLogger().get_logger().error(
                        f"Failed to remove container {container.name}: {e}\n"
                        f"{traceback.format_exc()}"
                    )

        clean(self.container_oracle)
        clean(self.container_model)

        # remove instance image to save disk space
        matched_image = find_image_instance(self.client, self.instance_id)
        if matched_image and not self.preserve:
            InstanceLogger().get_logger().info(f"Attempting to remove container {matched_image}...")
            self.client.images.remove(matched_image, force=True)

    @staticmethod
    def short_public_apis(api2trace_oracle: dict, api2trace_model: dict, limit: int) -> list:
        # 某个 public api 有可能只在某个 patch 下被识别
        public_apis = set(api2trace_oracle.keys()) | set(api2trace_model.keys())
        public_apis_len = []
        for public_api in public_apis:
            min_len = 1000000000
            if public_api in api2trace_oracle:
                min_len = min(min_len, len(api2trace_oracle[public_api].splitlines()))
            if public_api in api2trace_model:
                min_len = min(min_len, len(api2trace_model[public_api].splitlines()))
            public_apis_len.append((public_api, min_len))
        public_apis_len.sort(key=lambda x: x[1])
        return [i[0] for i in public_apis_len][:limit]

    def run_tests_check_interesting(self, container: Container, time_tag: float, repo_path: str, modified_functions: dict, timeout: int, test_path_relative: str, gen_test_file: str):
        time_id = str(time_tag).replace("-", "_").replace(".", "_")
        test_file_name = f"{self.instance_id}_{time_id}".replace("-", "_").replace(".", "_") + ".py"
        test_file_path = os.path.join(repo_path, test_path_relative, test_file_name)
        test_file_path_relative = os.path.join(test_path_relative, test_file_name)

        container_create_text(
            container=container,
            text=gen_test_file,
            target_path=test_file_path,
            tmp_path=os.path.join(GEN_TESTS, test_file_name)
        )

        stacktraces, _, test_output = run_tests_for_stacktrace(container, self.agent_name, self.repo, self.version, repo_path, modified_functions, [test_file_path_relative], timeout, False, self.instance_id, True, self.cache_runall)
        public_api2test_func, _, _ = retrieve_public_apis(container, stacktraces, repo_path)
        test_func2public_apis = defaultdict(set)
        for public_api, test_func_dict in public_api2test_func.items():
            for test_func in test_func_dict.keys():
                test_func2public_apis[test_func].add(public_api)
        if len(test_output):
            output_str = list(test_output.values())[0]
        else:
            output_str = ""
        return output_str, test_func2public_apis


    def run_gen_test_raw(self, gen_test_file: str, container: Container, repo_path: str, test_path_relative: str, timeout: int):
        test_file_name = os.path.basename(f"{self.instance_id}-{str(time.time()).replace('.', '_')}.py")
        test_file_relative = os.path.join(test_path_relative, test_file_name)
        test_file_path = os.path.join(repo_path, test_file_relative)

        container_create_text(
            container=container,
            text=gen_test_file,
            target_path=test_file_path,
            tmp_path=os.path.join(GEN_TESTS, test_file_name+str(time.time()))
        )
        output_str = container_run_test(
            container=container,
            test_file_name=test_file_relative,
            repo_path=repo_path,
            gen_test_file="",
            test_path_relative="",
            repo=self.repo,
            version=self.version,
            timeout=timeout,
            new_test=True
        )
        return output_str

    def filter_flaky(self, timeout: int, generated_list: list, flaky_iterations: int):

        def filter_py_name_set(result_set: set):
            ret_set = set()
            mapping = dict()
            for test_name in result_set:
                test_name_original = str(test_name)
                if ".py" in test_name:
                    test_name = test_name[test_name.rfind(".py")+3:]
                if "django" in self.repo and "(" in test_name and "django__django" in test_name:
                    test_name = test_name[:test_name.find("(")]
                ret_set.add(test_name)
                mapping[test_name] = test_name_original
            return ret_set, mapping

        ret = []
        self.prepare()
        try:
            eval_scripts_oracle = self.eval_scripts.replace("/testbed", "/testbed_oracle")
            self.prepare_working_directory(self.container_oracle, self.oracle_patch, "testbed_oracle",
                                           eval_scripts_oracle)

            eval_scripts_model = self.eval_scripts.replace("/testbed", "/testbed_model")
            self.prepare_working_directory(self.container_model, self.model_patch, "testbed_model", eval_scripts_model)

            modified_tests = target_functions(self.container_oracle, "/testbed_oracle", self.test_patch)
            first_example_test_path = list(modified_tests.keys())[0]
            test_path_relative = first_example_test_path[:len(first_example_test_path) -
                                                          len(os.path.basename(first_example_test_path))]

            for result_dict in generated_list:
                if "differential_tests" not in result_dict or not result_dict["differential_tests"]:
                    ret.append(result_dict)
                    continue
                differential_tests, test_mapping = filter_py_name_set(set(result_dict["differential_tests"]))
                gen_test_file = str(result_dict["gen_test_file"])
                if len(differential_tests) == 0:
                    ret.append(result_dict)
                    continue

                oracle_always_passed = set()
                oracle_once_failed = set()
                output_str_oracle = ""
                i = 0
                while i < flaky_iterations:
                    i += 1
                    output_str = self.run_gen_test_raw(
                        gen_test_file=gen_test_file,
                        container=self.container_oracle,
                        repo_path="/testbed_oracle",
                        test_path_relative=test_path_relative,
                        timeout=timeout
                    )
                    if "/testbed_model: No such file or directory" in output_str:
                        i -= 1
                        continue
                    if output_str == "timeout":
                        oracle_always_passed = set()
                        oracle_once_failed = set()
                        break
                    oracle_passed_set, oracle_failed_set = retrieve_test_results(output_str, self.repo, new_test=True)
                    oracle_passed_set, _ = filter_py_name_set(oracle_passed_set)
                    oracle_failed_set, _ = filter_py_name_set(oracle_failed_set)
                    output_str_oracle = output_str

                    if self.instance_id == "sympy__sympy-21379" and (any(f for f in oracle_passed_set if f.endswith("::test")) or any(f for f in oracle_failed_set if f.endswith("::test"))):
                        oracle_always_passed = set()
                        oracle_once_failed = set()
                        break

                    if i == 1:
                        oracle_always_passed = oracle_passed_set
                    else:
                        oracle_always_passed &= oracle_passed_set
                    oracle_once_failed |= oracle_failed_set

                model_always_passed = set()
                model_once_failed = set()
                output_str_model = ""
                i = 0
                timeout_count = 0
                model_timeout = False
                while i < flaky_iterations:
                    if len(oracle_always_passed) == 0 and len(oracle_once_failed) == 0:
                        break
                    i += 1
                    output_str = self.run_gen_test_raw(
                        gen_test_file=gen_test_file,
                        container=self.container_model,
                        repo_path="/testbed_model",
                        test_path_relative=test_path_relative,
                        timeout=timeout
                    )
                    if "/testbed_oracle: No such file or directory" in output_str:
                        i -= 1
                        continue
                    if output_str == "timeout":
                        timeout_count += 1
                        if timeout_count >= 3:
                            # three strikes, and you are out
                            model_timeout = True
                            break
                    model_passed_set, model_failed_set = retrieve_test_results(output_str, self.repo, new_test=True)
                    model_passed_set, _ = filter_py_name_set(model_passed_set)
                    model_failed_set, _ = filter_py_name_set(model_failed_set)
                    output_str_model = output_str

                    if len(oracle_always_passed) == 0 and len(model_passed_set) == 0:
                        model_always_passed = set()
                        model_once_failed = set()
                        break

                    if i == 1:
                        model_always_passed = model_passed_set
                    else:
                        model_always_passed &= model_passed_set
                    model_once_failed |= model_failed_set

                InstanceLogger().get_logger().info(f"oracle_always_passed: \n\n{pprint.pformat(oracle_always_passed)}\n\n")
                InstanceLogger().get_logger().info(f"oracle_once_failed: \n\n{pprint.pformat(oracle_once_failed)}\n\n")
                InstanceLogger().get_logger().info(f"model_always_passed: \n\n{pprint.pformat(model_always_passed)}\n\n")
                InstanceLogger().get_logger().info(f"model_once_failed: \n\n{pprint.pformat(model_once_failed)}\n\n\n\n")

                oracle_failed_dt = oracle_once_failed & model_always_passed
                model_failed_dt = model_once_failed & oracle_always_passed

                InstanceLogger().get_logger().info(f"oracle_failed_dt: \n\n{pprint.pformat(oracle_failed_dt)}\n\n")
                InstanceLogger().get_logger().info(f"model_failed_dt: \n\n{pprint.pformat(model_failed_dt)}\n\n")

                final_dt = oracle_failed_dt | model_failed_dt

                InstanceLogger().get_logger().info(f"final_dt: \n\n{pprint.pformat(final_dt)}\n\n")
                InstanceLogger().get_logger().info(f"differential_tests: \n\n{pprint.pformat(differential_tests)}\n\n")

                if (final_dt & differential_tests) or model_timeout:
                    result_dict["oracle_output"] = output_str_oracle
                    result_dict["model_output"] = output_str_model
                if len(differential_tests - final_dt) and not model_timeout:
                    InstanceLogger().get_logger().info(f"Filtered differential tests: \n\n{pprint.pformat(differential_tests - final_dt)}\n\n"
                                                       f"{gen_test_file}")

                    InstanceLogger().get_logger().info(f"result_dict[\"differential_tests\"]: \n\n{pprint.pformat(result_dict['differential_tests'])}\n\n")

                    differential_tests = differential_tests & final_dt
                    differential_tests_old_name = set({test_mapping[test_name] for test_name in differential_tests})

                    result_dict["differential_tests"] = list(differential_tests_old_name)

                    InstanceLogger().get_logger().info(f"result_dict[\"differential_tests\"]: \n\n{pprint.pformat(result_dict['differential_tests'])}\n\n")

                ret.append(result_dict)
        except:
            InstanceLogger().get_logger().error(f"Failed to filter flaky tests: {traceback.format_exc()} \n")
        finally:
            self.clean_containers()

        self.results = ret

    def run(self, timeout, max_repair: int = 2, n: int = 1, no_relevant: bool = False, max_api: int = 10, runall: bool = True):
        success = False
        self.prepare()

        # running commands
        # by default the repo is in /testbed
        try:
            # preparing the working directories
            # no test is to be run here
            # working directory for the oracle patch
            eval_scripts_oracle = self.eval_scripts.replace("/testbed", "/testbed_oracle")
            self.prepare_working_directory(self.container_oracle, self.oracle_patch, "testbed_oracle",
                                           eval_scripts_oracle)

            # # working directory for the model patch
            eval_scripts_model = self.eval_scripts.replace("/testbed", "/testbed_model")
            self.prepare_working_directory(self.container_model, self.model_patch, "testbed_model", eval_scripts_model)

            # find target methods
            modified_functions_oracle = target_functions(self.container_oracle, "/testbed_oracle",
                                                         self.oracle_patch)
            modified_functions_model = target_functions(self.container_model, "/testbed_model",
                                                        self.model_patch)

            real_modification = self.check_real_modification(modified_functions_oracle, modified_functions_model)
            if not real_modification:
                InstanceLogger().get_logger().info(f"Model patch and oracle patch are identical for {self.instance_id}. Aborting...")
                return False

            modified_funcs = merge_dict_set(modified_functions_oracle, modified_functions_model)
            modified_funcs = {filename: set(f[0] for f in funcs) for filename, funcs in modified_funcs.items()}
            modified_funcs_contents = target_functions_in_base(self.container_oracle, modified_funcs, "/testbed")
            modified_funcs_display = '\n'.join(f'[{name}]\n{contents}\n' for name, contents
                                               in modified_funcs_contents.items())
            InstanceLogger().get_logger().info(f"Modified functions: \n{modified_funcs_display}\n")

            modified_tests = target_functions(self.container_oracle, "/testbed_oracle", self.test_patch)
            modified_tests = {filename: set(f[0] for f in funcs) for filename, funcs in modified_tests.items()}
            modified_tests_contents = target_functions_in_base(self.container_oracle, modified_tests, "/testbed_oracle")
            modified_tests_display = '\n'.join(f'[{name}]\n{contents}\n' for name, contents
                                               in modified_tests_contents.items())
            InstanceLogger().get_logger().info(f"Triggering tests: \n{modified_tests_display}\n")

            modified_test_base_display = ""
            sliced_model_patch = ""
            test_modified_files = get_modified_files(self.test_patch)
            oracle_modified_files = get_modified_files(self.oracle_patch)
            model_modified_files = get_modified_files(self.model_patch)
            public_apis_all = set()
            api2test = dict()
            api2trace_oracle = dict()
            api2trace_model = dict()
            try:
                stacktraces_oracle, triggered_files_oracle, _ = run_tests_for_stacktrace(self.container_oracle, self.agent_name, self.repo, self.version,
                                                              "/testbed_oracle", modified_functions_oracle, list(test_modified_files), timeout, runall, self.instance_id, self.cache_runall)
                stacktraces_model, triggered_files_model, _ = run_tests_for_stacktrace(self.container_model, self.agent_name, self.repo, self.version,
                                                             "/testbed_model", modified_functions_model, list(test_modified_files), timeout, runall, self.instance_id, self.cache_runall)
                model_modified_files = model_modified_files & triggered_files_model

                api2test_oracle, api2relevant_oracle, api2trace_oracle = retrieve_public_apis(
                    self.container_oracle, stacktraces_oracle, "/testbed_oracle")
                api2test_model, api2relevant_model, api2trace_model = retrieve_public_apis(
                    self.container_model, stacktraces_model, "/testbed_model")
                public_apis_all = set(api2trace_oracle.keys()) | set(api2trace_model.keys())

                # after clearing model patch, check again whether model patch and oracle patch are identical
                modified_functions_model = {key: value for key, value in modified_functions_model.items() if key in triggered_files_model}
                real_modification = self.check_real_modification(modified_functions_oracle, modified_functions_model)
                if not real_modification:
                    InstanceLogger().get_logger().info(f"Model patch and oracle patch are identical for {self.instance_id}. Aborting...")
                    return False

                triggered_modified_files = triggered_files_oracle | triggered_files_model
                sliced_model_patch = slice_patch(self.model_patch, triggered_modified_files)
                InstanceLogger().get_logger().info(f"[Sliced Model Patch]: \n{sliced_model_patch}\n")
                if len(triggered_modified_files):
                    modified_funcs = {key: value for key, value in modified_funcs.items() if key in triggered_modified_files}

                api2test = merge_nested_dict(api2test_oracle, api2test_model)
                api2relevant = merge_dict_set(api2relevant_oracle, api2relevant_model)
                public_apis = self.short_public_apis(api2trace_oracle, api2trace_model, max_api)
                if len(public_apis) == 0:
                    public_apis = [("", "")]

                InstanceLogger().get_logger().info(f"[API2test]\n\n{pprint.pformat(api2test, indent=4)}\n\n")
                InstanceLogger().get_logger().info(f"[API2relevant]\n\n{pprint.pformat(api2relevant, indent=4)}\n\n")
                InstanceLogger().get_logger().info(f"[API2trace_oracle]\n\n" + "\n\n".join([f"{public_api}\n{trace}" for public_api, trace in api2trace_oracle.items()]))
                InstanceLogger().get_logger().info(f"[API2trace_model]\n\n" + "\n\n".join([f"{public_api}\n{trace}" for public_api, trace in api2trace_model.items()]))
            except:
                InstanceLogger().get_logger().error(
                    f"Failed to retrieve interesting functions: {traceback.format_exc()} \n"
                    f"Using full file as input to LLM. ")
                public_apis = [("", "")]

            if public_apis == [("", "")]:
                api2test = {
                    public_api: { (file, func_name): set() for file, focal_list in modified_tests.items()
                                        for func_name in focal_list } for public_api in public_apis
                }
                api2relevant = {
                    public_api: set((file, func_name) for file, focal_list in modified_funcs.items()
                                        for func_name in focal_list) for public_api in public_apis
                }

            api2test_contents = dict()
            api2relevant_contents = dict()
            for public_api in public_apis:
                interesting_tests = api2test[public_api]
                if no_relevant:
                    relevant_functions = {public_api}
                elif public_api != ("", ""):
                    relevant_functions = api2relevant[public_api] | {public_api}  # add public api to the relevant
                else:
                    relevant_functions = api2relevant[public_api]

                non_test_relevant_funcs = {(file, func_name) for file, func_name in relevant_functions if
                                           not is_test_file(file)}
                slimmed_relevant_files = slim_files(self.container_oracle, modified_funcs, non_test_relevant_funcs,
                                                    "/testbed", public_api)
                slimmed_relevant_files_display = '\n'.join(f'[{name}]\n{contents}\n' for name, contents in slimmed_relevant_files.items())

                relevant_tests = set(interesting_tests.keys())
                relevant_tests |= relevant_functions - non_test_relevant_funcs
                slimmed_test_files = slim_files(self.container_oracle, dict(), relevant_tests,
                                                "/testbed_oracle", public_api, callsites=interesting_tests)

                # in case there are too many example tests
                slimmed_test_files = limit_test_files(slimmed_test_files, api2trace_oracle.get(public_api, None), api2trace_model.get(public_api, None))
                slimmed_test_files_display = '\n'.join(f'[{name}]\n{contents}\n' for name, contents in slimmed_test_files.items())

                api2test_contents[public_api] = slimmed_test_files_display
                api2relevant_contents[public_api] = slimmed_relevant_files_display

            InstanceLogger().get_logger().info(f"public APIs to be tested: \n{pprint.pformat(set(api2relevant_contents.keys()))}")
            for public_api in public_apis:
                slimmed_test_files_display = api2test_contents[public_api]
                slimmed_relevant_files_display = api2relevant_contents[public_api]
                example_trace_oracle = api2trace_oracle.get(public_api, None)
                example_trace_model = api2trace_model.get(public_api, None)
                if public_api != ("", ""):
                    prompt_user = get_user(
                        target_file=slimmed_relevant_files_display,
                        patch_1=self.oracle_patch,
                        patch_2=sliced_model_patch if sliced_model_patch else self.model_patch,
                        example_test=slimmed_test_files_display,
                        public_apis=[public_api] if public_api != ("", "") else None,
                        trace_oracle=example_trace_oracle,
                        trace_model=example_trace_model
                    )
                else:
                    prompt_user = get_user_old(
                        target_file=slimmed_relevant_files_display,
                        patch_1=self.oracle_patch,
                        patch_2=sliced_model_patch if sliced_model_patch else self.model_patch,
                        example_test=slimmed_test_files_display
                    )

                responses, usage, message = get_response(get_system(), prompt_user, n=n)
                for idx, gen in enumerate(responses):
                    if not gen:
                        InstanceLogger().get_logger().error(f"LLM does not return anything. ")
                        continue
                    gen_test_file = retrieve_gen(gen)

                    # heuristic: using the first example test file path
                    first_example_test_path = list(modified_tests.keys())[0]
                    test_path_relative = first_example_test_path[:len(first_example_test_path) -
                                                                  len(os.path.basename(first_example_test_path))]

                    if gen_test_file == "":
                        InstanceLogger().get_logger().warning(f"LLM returns no python snippets. ")
                        continue

                    # try to repair if oracle failed
                    repair_try = 0
                    while True:
                        repair_try += 1

                        time_tag = time.time()
                        test_output_oracle, test_func2public_apis_oracle = self.run_tests_check_interesting(
                            container=self.container_oracle,
                            time_tag=time_tag,
                            repo_path="/testbed_oracle",
                            modified_functions=modified_functions_oracle,
                            timeout=timeout,
                            test_path_relative=test_path_relative,
                            gen_test_file=gen_test_file
                        )
                        if test_output_oracle == "timeout":
                            # oracle timeout, abort this test
                            self.results.append({
                                "idx": idx,
                                "gen_test_file": gen_test_file,
                                "differential_tests": [],
                            })
                            break
                        oracle_passed, oracle_failed = retrieve_test_results(test_output_oracle, self.repo, True)
                        InstanceLogger().get_logger().info(
                            f"Oracle test result: \n[PASSED]\n{pprint.pformat(oracle_passed)}\n"
                            f"[FAILED]\n{pprint.pformat(oracle_failed)}\n"
                        )

                        test_output_model, test_func2public_apis_model = self.run_tests_check_interesting(
                            container=self.container_model,
                            time_tag=time_tag,
                            repo_path="/testbed_model",
                            modified_functions=modified_functions_model,
                            timeout=timeout,
                            test_path_relative=test_path_relative,
                            gen_test_file=gen_test_file
                        )

                        model_timeout = False
                        if test_output_model == "timeout":
                            # all failed, we don't know which test causes timeout
                            model_timeout = True
                            model_passed = set()
                            model_failed = oracle_failed | oracle_passed
                        else:
                            model_passed, model_failed = retrieve_test_results(test_output_model, self.repo, True)
                        InstanceLogger().get_logger().info(
                            f"Model test result: \n[PASSED]\n{pprint.pformat(model_passed)}\n"
                            f"[FAILED]\n{pprint.pformat(model_failed)}\n"
                        )
                        test_func2public_apis = merge_dict_set(test_func2public_apis_oracle, test_func2public_apis_model)
                        InstanceLogger().get_logger().info(f"[test_func2public_apis]\n{pprint.pformat(test_func2public_apis)}\n")

                        differential_tests = list((oracle_passed & model_failed) | (oracle_failed & model_passed))
                        interesting_diff_tests = dict()
                        if differential_tests:
                            InstanceLogger().get_logger().info(
                                "\n" + "=" * 20 +
                                f" Successfully generated a differential test for {self.instance_id}! " + "=" * 20 +
                                f"\n[Differential tests]\n{pprint.pformat(differential_tests)}\n"
                            )

                            interesting_diff_tests = get_interesting_diff_tests(gen_test_file, differential_tests, test_func2public_apis, public_apis_all)
                            if interesting_diff_tests:
                                InstanceLogger().get_logger().info(
                                    "\n" + "=" * 20 +
                                    f" Successfully generated an interesting differential test for {self.instance_id}! " + "=" * 20 +
                                    f"\n[Interesting Differential tests]\n{pprint.pformat(interesting_diff_tests)}\n"
                                )
                                success = True

                        self.results.append({
                            "idx": idx,
                            "gen_test_file": gen_test_file,
                            "differential_tests": list(interesting_diff_tests.keys()),
                        })
                        # repairing goes on even though a differential test is found
                        if not oracle_failed or repair_try > max_repair:
                            break

                        # try to repair the failed test
                        gen, usage, message = gpt_repair(gen_test_file, test_output_oracle, modified_test_base_display)
                        gen_test_file = retrieve_gen(gen)

            if not success:
                InstanceLogger().get_logger().info(
                    "\n" + "=" * 20 + f" Failed to generate a differential test for {self.instance_id}! " +
                    "=" * 20
                )
            return success

        finally:
            self.clean_containers()


def process_instance_test_all(agent_name: str, entry, ds_dict, time_tag: str, preserve: bool, timeout: int, cache_runall: bool):
    instance_id = entry["instance_id"]
    # Skip non-resolved instances

    InstanceLogger(
        logger_id=instance_id,
        logger_dir=time_tag
    )

    try:
        oracle = ds_dict[instance_id]
        oracle_patch = fix_short_hunk_patch(oracle["patch"])
        model_patch = fix_short_hunk_patch(entry["model_patch"])
        test_patch = fix_short_hunk_patch(oracle["test_patch"])

        instance = DiffSwe(
            agent_name=agent_name,
            instance_id=instance_id,
            model_patch=model_patch,
            oracle_patch=oracle_patch,
            test_patch=test_patch,
            base_commit=oracle["base_commit"],
            problem_statement=oracle["problem_statement"],
            hints=oracle["hints_text"],
            version=oracle["version"],
            repo=oracle["repo"],
            preserve=preserve,
            cache_runall=cache_runall
        )
        test_results = instance.run_original_all(timeout=timeout)
        return instance_id, test_results

    except:
        InstanceLogger().get_logger().error(f"Exception thrown in handling {instance_id}: \n{traceback.format_exc()}\n")
        return None


def test_all(agent_name: str, max_workers: int = 10, timeout: int = 3600, target_instance: str = None, preserve: bool = True, cache_runall: bool = True):
    all_preds = os.path.join(TOOL_RESULTS[agent_name], "all_preds.jsonl")
    results = os.path.join(TOOL_RESULTS[agent_name], "results.json")

    ret = dict()
    time_tag = f"test_all_{str(time.time())}"
    os.mkdir(os.path.join(LOGGING, time_tag))
    ds_dict = load_swebench_dict("verified")
    with open(results, "r") as results_file:
        results_content = json.load(results_file)
    resolved = results_content["resolved"]

    with open(all_preds, 'r', encoding='utf-8') as all_preds_file:
        all_preds_content = [json.loads(line) for line in all_preds_file]

    tasks = []
    for item in all_preds_content:
        instance_id = item["instance_id"]
        if instance_id not in resolved:
            continue
        if target_instance is not None and instance_id != target_instance:
            continue
        tasks.append(item)
    random.shuffle(tasks)

    # Use ProcessPoolExecutor to parallelize processing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_instance_test_all, agent_name, entry, ds_dict, time_tag, preserve, timeout, cache_runall)
            for entry in tasks
        ]

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                instance_id, test_results = result
                ret[instance_id] = test_results

    # Save results to a JSON file
    output_path = os.path.join(LOGGING, f"{agent_name}_testall.json")
    with open(output_path, "w") as result_file:
        json.dump(ret, result_file, indent=4)


def process_instance_main(agent_name: str, entry, ds_dict, time_tag: str, n: int, max_repair: int, preserve: bool, runall: bool, timeout: int, cache_runall: bool):
    instance_id = entry["instance_id"]
    # Skip non-resolved instances

    InstanceLogger(
        logger_id=instance_id,
        logger_dir=time_tag
    )

    try:
        oracle = ds_dict[instance_id]
        oracle_patch = fix_short_hunk_patch(oracle["patch"])
        model_patch = fix_short_hunk_patch(entry["model_patch"])
        test_patch = fix_short_hunk_patch(oracle["test_patch"])
        base_commit = oracle["base_commit"]
        problem_statement = oracle["problem_statement"]
        hints_text = oracle["hints_text"]
        repo = oracle["repo"]
        version = oracle["version"]

        instance = DiffSwe(
            agent_name=agent_name,
            instance_id=instance_id,
            model_patch=model_patch,
            oracle_patch=oracle_patch,
            test_patch=test_patch,
            base_commit=base_commit,
            problem_statement=problem_statement,
            hints=hints_text,
            version=version,
            repo=repo,
            preserve=preserve,
            cache_runall=cache_runall
        )
        success = instance.run(
            n=n,
            runall=runall,
            timeout=timeout,
            max_repair=max_repair
        )

        return instance_id, instance.results, success

    except:
        InstanceLogger().get_logger().error(f"Exception thrown in handling {instance_id}: \n{traceback.format_exc()}\n")
        return None


def main_parallel(agent_name: str, target_instance: str = None, n: int = 10, max_repair: int = 2, max_workers: int = 10, preserve: bool = True,
                  runall: bool = True, timeout: int = 3600, cache_runall: bool = True):
    all_preds = os.path.join(TOOL_RESULTS[agent_name], "all_preds.jsonl")
    results = os.path.join(TOOL_RESULTS[agent_name], "results.json")

    ret = dict()
    time_tag = f"main_{str(time.time())}"
    os.mkdir(os.path.join(LOGGING, time_tag))
    ds_dict = load_swebench_dict("verified")
    with open(results, "r") as results_file:
        results_content = json.load(results_file)
    resolved = results_content["resolved"]

    with open(all_preds, 'r', encoding='utf-8') as all_preds_file:
        all_preds_content = [json.loads(line) for line in all_preds_file]

    tasks = []
    for item in all_preds_content:
        instance_id = item["instance_id"]

        if instance_id not in resolved:
            continue
        if target_instance is not None and instance_id != target_instance:
            continue

        tasks.append(item)
    random.shuffle(tasks)

    # Use ProcessPoolExecutor to parallelize processing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_instance_main, agent_name, entry, ds_dict, time_tag, n, max_repair, preserve, runall, timeout, cache_runall)
            for entry in tasks
        ]

        success_count, total_run = 0, len(tasks)
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                instance_id, test_results, success = result
                ret[instance_id] = test_results
                if success:
                    success_count += 1

    InstanceLogger().get_logger().info(f"Finished running with {success_count}/{total_run} successes. ")
    # Save results to a JSON file
    output_path = os.path.join(LOGGING, f"{agent_name}.json")
    with open(output_path, "w") as result_file:
        json.dump(ret, result_file, indent=4)


def process_instance_flaky(agent_name: str, entry, ds_dict, generated_list: list, time_tag: str, timeout: int, preserve: bool, flaky_iterations: int, cache_runall: bool):
    instance_id = entry["instance_id"]
    InstanceLogger(
        logger_id=instance_id,
        logger_dir=time_tag
    )

    try:
        oracle = ds_dict[instance_id]
        oracle_patch = fix_short_hunk_patch(oracle["patch"])
        model_patch = fix_short_hunk_patch(entry["model_patch"])
        test_patch = fix_short_hunk_patch(oracle["test_patch"])
        base_commit = oracle["base_commit"]
        problem_statement = oracle["problem_statement"]
        hints_text = oracle["hints_text"]
        repo = oracle["repo"]
        version = oracle["version"]

        instance = DiffSwe(
            agent_name=agent_name,
            instance_id=instance_id,
            model_patch=model_patch,
            oracle_patch=oracle_patch,
            test_patch=test_patch,
            base_commit=base_commit,
            problem_statement=problem_statement,
            hints=hints_text,
            version=version,
            repo=repo,
            preserve=preserve,
            cache_runall=cache_runall
        )
        instance.filter_flaky(
            timeout=timeout,
            generated_list=generated_list,
            flaky_iterations=flaky_iterations
        )

        return instance_id, instance.results

    except:
        InstanceLogger().get_logger().error(f"Exception thrown in handling {instance_id}: \n{traceback.format_exc()}\n")
        return None


def filter_flaky_tests(agent_name: str, max_workers: int, timeout: int, preserve: bool, flaky_iterations: int, cache_runall: bool = True):
    all_preds = os.path.join(TOOL_RESULTS[agent_name], "all_preds.jsonl")
    json_generated_path = os.path.join(LOGGING, f"{agent_name}.json")

    ret = dict()
    time_tag = f"main_{str(time.time())}"
    os.mkdir(os.path.join(LOGGING, time_tag))
    ds_dict = load_swebench_dict("verified")

    with open(all_preds, 'r', encoding='utf-8') as all_preds_file:
        all_preds_content = [json.loads(line) for line in all_preds_file]

    with open(json_generated_path, "r", encoding='utf-8') as json_generated_file:
        generated_results = dict(json.load(json_generated_file))
    success_instance_ids = {instance_id for instance_id, result_list in generated_results.items() if any(result_item for result_item in result_list if len(dict(result_item)["differential_tests"]))}

    tasks = []
    for item in all_preds_content:
        instance_id = item["instance_id"]
        if instance_id not in success_instance_ids:
            ret[instance_id] = dict(generated_results).get(instance_id, [])
            continue
        tasks.append((instance_id, item))
    random.shuffle(tasks)

    # Use ProcessPoolExecutor to parallelize processing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_instance_flaky, agent_name, entry, ds_dict, generated_results[instance_id], time_tag, timeout, preserve, flaky_iterations, cache_runall)
            for instance_id, entry in tasks
        ]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                instance_id, test_results = result
                ret[instance_id] = test_results

    # Save results to a JSON file
    output_path = os.path.join(LOGGING, f"{agent_name}_noflaky.json")
    with open(output_path, "w") as result_file:
        json.dump(ret, result_file, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Differentiating test for SWE-Bench. ')
    parser.add_argument('--filter_flaky', action='store_true', default=False, help='filter out flaky generated flaky tests. ')
    parser.add_argument('-o', '--original', action='store_true', default=False, help='run all original tests')
    parser.add_argument('-i', '--instance', type=str, help='instance_id')
    parser.add_argument('-n', '--choices', type=int, default=10, help='Number of choices for LLM to generate. ')
    parser.add_argument('-r', '--repair', type=int, default=2, help='Number of attempts to repair a generated test. ')
    parser.add_argument('-m', '--max_worker', type=int, default=1, help='Number of processes to use. ')
    parser.add_argument('--timeout', type=int, default=3600, help='Timeout for testing. ')
    parser.add_argument('-t', '--tool', type=str, required=True, help='The tool to be evaluated, one of [OpenHands, LearnByInteract, CodeStory]')
    parser.add_argument('--remove_image', action='store_true', default=False, help='remove instance image after running')
    parser.add_argument('--no_cache_runall', action='store_true', default=False, help='Do not dump or load runall caches')

    args = parser.parse_args()

    if args.original:
        print("running test_all")
        test_all(
            agent_name=args.tool,
            max_workers=args.max_worker,
            target_instance=args.instance,
            preserve=not args.remove_image,
            timeout=args.timeout,
            cache_runall=not args.no_cache_runall
        )
    elif args.filter_flaky:
        print("running filter_flaky")
        filter_flaky_tests(
            agent_name=args.tool,
            max_workers=args.max_worker,
            timeout=args.timeout,
            preserve=not args.remove_image,
            flaky_iterations=20
        )
    else:
        print("running main")
        main_parallel(
            agent_name=args.tool,
            target_instance=args.instance,
            n=args.choices,
            max_repair=args.repair,
            max_workers=args.max_worker,
            preserve=not args.remove_image,
            timeout=args.timeout,
            cache_runall=not args.no_cache_runall
        )
