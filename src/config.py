import os

LOGGING = ""
TEMP_PATH = ""
RUNALL_CACHE_PATH = ""
SWEBENCH_REPO = ""
OPENAI_API_KEY=""

# You do not have to modify the following settings
# dataset
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEBENCH_VERIFIED = os.path.join(project_root, 'data', 'dataset', 'swebench_verified')
_TOOL_RESULTS = os.path.join(project_root, 'data', 'tool_results')
TOOL_RESULTS = {
    "OpenHands": os.path.join(_TOOL_RESULTS, '20241029_OpenHands-CodeAct-2.1-sonnet-20241022_verified'),
    "LearnByInteract": os.path.join(_TOOL_RESULTS, '20250110_learn_by_interact_claude3.5'),
    "CodeStory": os.path.join(_TOOL_RESULTS, '20241221_codestory_midwit_claude-3-5-sonnet_swe-search'),
}


# temp path for generated files
GEN_TESTS = os.path.join(LOGGING, "diff_swe_tests")
if not os.path.exists(GEN_TESTS):
    os.makedirs(GEN_TESTS)
