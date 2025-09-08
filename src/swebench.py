from src.swebench_constants import MAP_REPO_VERSION_TO_SPECS, TEST_PYTEST
from src.swebench_log_parsers import MAP_REPO_TO_PARSER


def get_test_command(repo: str, version: str, directives: list[str], new_test: bool = False):
    if new_test and repo == "sympy/sympy":
        specs = TEST_PYTEST
    else:
        specs = MAP_REPO_VERSION_TO_SPECS[repo][version]["test_cmd"]
    test_command = " ".join(
        [
            specs,
            *get_test_directives(repo, directives),
        ]
    )
    return test_command


def get_test_directives(repo: str, directives: list[str]) -> list:
    # For Django tests, remove extension + "tests/" prefix and convert slashes to dots (module referencing)
    if repo == "django/django":
        directives_transformed = []
        for d in directives:
            d = d[: -len(".py")] if d.endswith(".py") else d
            d = d[len("tests/"):] if d.startswith("tests/") else d
            d = d.replace("/", ".")
            directives_transformed.append(d)
        directives = directives_transformed

    return directives


def get_logs_eval(test_output: str, repo: str) -> dict[str, str]:
    log_parser = MAP_REPO_TO_PARSER[repo]
    return log_parser(test_output)
