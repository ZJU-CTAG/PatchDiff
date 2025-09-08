import os
import pprint
import re
import traceback
from litellm import completion
from src.config import OPENAI_API_KEY
from src.instance_logger import InstanceLogger

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

def get_response(instruction, request, temperature=1, n=1):
    return get_response_litellm(instruction, request, temperature, n)

# models
# "claude-3-5-sonnet-20241022"
# "gpt-4o-2024-11-20"
# "gpt-4o-2024-08-06"
# "gpt-4o-mini-2024-07-18"
# "deepseek/deepseek-chat"
def get_response_litellm(instruction, request, temperature=1, n=1, model="gpt-4o-mini-2024-07-18"):
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": request}
    ]
    InstanceLogger().get_logger().info(f"###PROMPT_SYSTEM###\n\n{instruction}\n")
    InstanceLogger().get_logger().info(f"###PROMPT_REQUEST###\n\n{request}\n")

    if "deepseek" in model:
        response_contents = []
        usage = {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0
        }
        try:
            for i in range(n):
                response = completion(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    stream=False,
                    num_retries=3,
                    max_tokens=8192     # default is 4k
                )
                InstanceLogger().get_logger().info(f"###LLM_RESPONSE###\n\n{pprint.pformat(response)}\n")

                choices = response.choices
                if not len(choices):
                    InstanceLogger().get_logger().error(f"LLM did not return any choices. ")
                    continue
                response_contents += [choice.message.content for choice in choices]
                usage["completion_tokens"] += response.usage["completion_tokens"]
                usage["prompt_tokens"] += response.usage["prompt_tokens"]
                usage["total_tokens"] += response.usage["total_tokens"]
        except:
            InstanceLogger().get_logger().error(f"Error in get_response: \n{traceback.format_exc()}\n")
        return response_contents, usage, messages
    else:
        try:
            response = completion(
                model=model,
                messages=messages,
                temperature=temperature,
                stream=False,
                n=n,
                num_retries=3
            )
            InstanceLogger().get_logger().info(f"###LLM_RESPONSE###\n\n{pprint.pformat(response)}\n")

            choices = response.choices
            if not len(choices):
                InstanceLogger().get_logger().error(f"LLM did not return any choices. ")
                return ""
            response_contents = [choice.message.content for choice in choices]
            InstanceLogger().get_logger().info(f"###LLM_RESPONSE_CONTENT###\n\n" + ("\n\n" + "-"*50 + "\n\n").join([c.message.content for c in choices]))
            return response_contents, response.usage, messages
        except:
            InstanceLogger().get_logger().error(f"Error in get_response: \n{traceback.format_exc()}\n")
            return [], {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0}, messages


def retrieve_gen(response: str):
    python_snippets = re.findall(r"```python([\s\S]*?)```", response)
    if len(python_snippets) == 0:
        InstanceLogger().get_logger().warning(f"No python snippets found in response. ")
        return ""
    elif len(python_snippets) > 1:
        InstanceLogger().get_logger().warning(f"Multiple snippets detected in response. Using the longest one as gen. ")

    python_snippets.sort(key=lambda s: len(s.splitlines()), reverse=True)
    InstanceLogger().get_logger().info(f"Retrieved python snippet from the response: \n{python_snippets[0]}\n")
    return python_snippets[0]


def get_system():
    return """\
You are an assistant specializing in software testing. Your task is to generate a Python test file to distinguish two \
patches by testing the specified function. Analyze how changes to the modified function affect the behavior of the \
specified function and create tests accordingly.
"""

def get_user_old(target_file: str, patch_1: str, patch_2: str, example_test: str = None,
             use_func: bool = False):
    return f"""\
Based on the provided code and patch details, carefully analyze the two patches step-by-step to determine if there \
is any semantic difference between them. Use Chain of Thought (CoT) reasoning to walk through your thought process, \
considering the behavior and impact of each patch on the code.
If you identify any differences, create a new test file that passes with one patch but fails with the other. \
The test should differentiate between patches using only assertions, without printing any output. \
In your analysis, be sure to explicitly reason about why each test would behave differently under each patch.
You are encouraged to generate as many test functions as you can in the test file to elicit a distinction.
Note that you should never ask for additional information.
{'Some example test files are provided for you to reference if you are not familiar with the API usage.'
    if example_test is not None else ''}
Here is the information you need to complete this task:

{'Target file' if not use_func else 'Modified functions'}:
{target_file}

Patch 1:
{patch_1}

Patch 2:
{patch_2}
""" + (f"""\

The example test files for reference:
{example_test}
""" if example_test is not None and example_test.strip() else "")



def get_user(target_file: str, patch_1: str, patch_2: str, example_test: str = None,
             public_apis: list[tuple[str, str]] = None, trace_oracle: str = None, trace_model: str = None):
    return f"""\
Based on the provided code and patch details, carefully analyze the two patches step-by-step to determine if there is \
any semantic difference between them. Use Chain of Thought (CoT) reasoning to walk through your thought process, \
analyzing the relationship between the specified function to be tested and the patch modified functions. Investigate \
how the changes made to the modified functions affect the behavior of the specified function to be tested.
Once the relationship and impact are clear, create a new test file that targets the specified function and semantically differentiates \
between the patches (passes with one patch but fails with the other). The test should use only assertions (without printing output) \
and explain why the behavior of the specified function changes under each patch.
You are encouraged to generate as many test functions as you can in the test file to elicit a distinction.
Note that you should never ask for additional information.
{'Some example test files and corresponding call traces are provided for you to understand the system. '
    if example_test is not None else ''}
Here is the information you need to complete this task:
""" + \
(("\nFunctions you should test with:\n\n" +
"\n".join(f"{file} - {func}" for file, func in public_apis) + "\n"
  ) if public_apis is not None else "") + \
f"""
Relevant files:
{target_file}

Patch 1:
{patch_1}

Patch 2:
{patch_2}
""" + (f"""\

The example test files for reference:
{example_test}
""" if example_test is not None and example_test.strip() else "") + (f"""\

The call trace calling {public_apis[0][1]}{" in the example test file" if example_test else ""} after applying patch 1: 
{trace_oracle}
""" if trace_oracle is not None else "")  + (f"""\

The call trace calling {public_apis[0][1]}{" in the example test file" if example_test else ""} after applying patch 2: 
{trace_model}
""" if trace_model is not None else "")


SYSTEM_REPAIR = """\
You are an assistant specializing in software development and testing. Given a Python test file and a corresponding \
error message, your task is to analyze why the test file includes errors and suggest corrections. 
"""

USER_REPAIR = """\
Here is the Python test file, the associated error message, \
and a reference test file for context if you are unfamiliar with the API usage. \
Please analyze the issue, identify its cause, and provide corrections. Return the revised test file. \
If the test failed due to assertions, adjust the failed assertions to make the test pass.
Ensure the code is formatted within "```python ```" blocks.

Test File:
{}

Error Message: 
{}

Example Test File: 
{}
"""

USER_REPAIR_NO_EXAMPLE = """\
Here is the Python test file and the associated error message. \
Please analyze the issue, identify its cause, and provide corrections. Return the revised test file. \
If the test failed due to assertions, adjust the failed assertions to make the test pass.
Ensure the code is formatted within "```python ```" blocks.

Test File:
{}

Error Message: 
{}
"""

TMP_RESPONSE = """\
```python
```
"""


def gpt_repair(buggy_test_file: str, err_msg: str, example_test_contents: str = None):
    if example_test_contents and len(example_test_contents.splitlines()) <= 200:
        user_repair = USER_REPAIR.format(buggy_test_file, err_msg, example_test_contents)
    else:
        user_repair = USER_REPAIR_NO_EXAMPLE.format(buggy_test_file, err_msg)
    # response = get_response_litellm(SYSTEM_REPAIR, user_repair)
    responses, usage, message = get_response(SYSTEM_REPAIR, user_repair, n=1)
    if len(responses) == 0:
        InstanceLogger().get_logger().error(f"LLM returns nothing for repairing advices. ")
        return "", usage, message
    response = responses[0]
    InstanceLogger().get_logger().info(f"Repairing runtime error: \nGen: \n{buggy_test_file}\nError message: \n{err_msg}\n")
    InstanceLogger().get_logger().info(f"Response: \n{response}\n")
    return response, usage, message


