import pprint
import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Node
from src.instance_logger import InstanceLogger

query_class_content = """\
(class_definition) @class
"""

query_potential_comments_content = """\
(string) @string
(comment) @comment
"""

# for Python, functions may not be defined in a class (different from Java)
# query_function_content = """\
# (class_definition
#   body: (block
#     [
#       (function_definition) @function
#       (decorated_definition) @function
#     ]?
#   )
# )
# """

query_function_content = """\
(function_definition) @function
"""


class TreeSitterClient:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            cls._instance.PY_LANGUAGE = Language(tspython.language())
            cls._instance.parser = Parser(cls._instance.PY_LANGUAGE)

            # create queries
            cls._instance.query_class = cls._instance.PY_LANGUAGE.query(query_class_content)
            cls._instance.query_function = cls._instance.PY_LANGUAGE.query(query_function_content)
            cls._instance.query_potential_comments = cls._instance.PY_LANGUAGE.query(query_potential_comments_content)

        return cls._instance

    @classmethod
    def parse(cls, code_bytes):
        return cls._instance.parser.parse(code_bytes)

    @classmethod
    def _capture_query_class(cls, root_node):
        return cls._instance.query_class.captures(root_node)

    @classmethod
    def _capture_query_function(cls, root_node):
        return cls._instance.query_function.captures(root_node)

    @classmethod
    def _capture_query_potential_comments(cls, root_node):
        return cls._instance.query_potential_comments.captures(root_node)

    @classmethod
    def get_outer_class_nodes(cls, root_node):
        ret = []
        capture_class = cls._capture_query_class(root_node)
        for class_node in capture_class.get("class", []):

            outer_class = True
            current = class_node.parent
            while current is not None:
                if current.type in ["function_definition", "class_definition"]:
                    outer_class = False
                    break
                current = current.parent

            if outer_class:
                if class_node.parent is not None and class_node.parent.type == "decorated_definition":
                    ret.append(class_node.parent)
                else:
                    ret.append(class_node)
        return ret

    @classmethod
    def get_function_nodes(cls, any_node: Node):
        """
        returning exceptionally inner functions nodes
        :param any_node:
        :return:
        """
        all_function_nodes = []
        capture_function = cls._capture_query_function(any_node)
        for function_node in capture_function.get("function", []):
            if function_node.parent is not None and function_node.parent.type == "decorated_definition":
                function_node = function_node.parent
            all_function_nodes.append(function_node)

        # filter out inner functions
        all_function_nodes.sort(key=lambda x: (x.start_point[0], x.start_point[1], -x.end_point[0], -x.end_point[1]))
        outer_functions = []
        for curr in all_function_nodes:
            is_contained = False
            for parent in outer_functions:
                # if current function node is contained by another function node
                if curr.start_point >= parent.start_point and curr.end_point <= parent.end_point:
                    is_contained = True
                    break
            if not is_contained:
                outer_functions.append(curr)
        return outer_functions

    @classmethod
    def get_field(cls, field_name, any_node, code_str):
        name_identifier_node = any_node.child_by_field_name(field_name)
        if name_identifier_node is None and any_node.type == "decorated_definition":
            definition_node = any_node.child_by_field_name("definition")
            if definition_node is not None:
                name_identifier_node = definition_node.child_by_field_name(field_name)
        if name_identifier_node is None:
            InstanceLogger().get_logger().error(f"Field {field_name} not found for \n{cls.retrieve_string_node(code_str, any_node)}\n")
            return ""
        return cls.retrieve_string_node(code_str, name_identifier_node)

    @classmethod
    def get_line_list(cls, code_str, start_line, end_line):
        lines = code_str.splitlines(keepends=True)
        lines = lines[start_line:end_line + 1]
        return lines

    @classmethod
    def retrieve_string_slice(cls, code_str: str, start_point, end_point):
        string_list = cls.get_line_list(code_str, start_point[0], end_point[0])
        string_list[-1] = string_list[-1][:end_point[1]]
        string_list[0] = string_list[0][start_point[1]:]
        return "".join(string_list)

    @classmethod
    def retrieve_string_node(cls, code_str: str, node):
        return cls.retrieve_string_slice(code_str, node.start_point, node.end_point)

    @classmethod
    def retrieve_string_node_lines(cls, code_str: str, node):
        return "".join(cls.get_line_list(code_str, node.start_point[0], node.end_point[0]))

    @classmethod
    def display_ast(cls, root, func, depth=0):
        print(" - " * depth, root.type)
        pprint.pprint(cls.retrieve_string_slice(func, root.start_point, root.end_point))
        print("-" * 100)
        for child in root.children:
            cls.display_ast(child, func, depth + 1)

    @classmethod
    def same_position(cls, node_1, node_2):
        return node_1.start_point == node_2.start_point and node_1.end_point == node_2.end_point

    @classmethod
    def get_functions_by_l(cls, file_contents: str, lines: set[int]):
        """
        extract function names based on code lines
        line number starts from 1
        :param file_contents:
        :param lines:
        :return:
        """
        ret = []
        parsed_tree = cls._instance.parser.parse(file_contents.encode("utf-8"))
        outer_function_nodes = cls.get_function_nodes(parsed_tree.root_node)
        for function_node in outer_function_nodes:
            start_line = function_node.start_point[0] + 1
            end_line = function_node.end_point[0] + 1
            if any(start_line <= l <= end_line for l in lines):
                func_name = cls.get_func_fullname(file_contents, function_node)
                if func_name.endswith("?"):
                    InstanceLogger().get_logger().error(
                        f"Failed to retrieve function name: \n\n{cls.retrieve_string_node(file_contents, function_node)}\n\n")
                else:
                    ret.append((func_name, function_node.start_point, function_node.end_point))
        return ret

    @classmethod
    def get_func_fullname(cls, file_contents: str, function_node: Node):
        outer_classes = cls.get_outer_class(file_contents, function_node)
        func_name = cls.get_field("name", function_node, file_contents)
        if not func_name:
            func_name = "?"
        if len(outer_classes) != 0:
            func_name = ".".join(outer_classes) + "::" + func_name
        return func_name

    @classmethod
    def get_function_fullname_by_l(cls, file_contents: str, line: int):
        funcs = cls.get_functions_by_l(file_contents, {line})
        if not len(funcs):
            InstanceLogger().get_logger().error(f"Failed to retrieve function name at line {line}: \n\n{file_contents}\n\n")
            return ""
        return funcs[0][0]

    @classmethod
    def get_functions_fullname_by_l(cls, file_contents: str, lines: set[int]):
        funcs = cls.get_functions_by_l(file_contents, lines)
        return [func[0] for func in funcs]

    @classmethod
    def get_outer_class(cls, file_contents: str, node: Node):
        ret = []
        current = node.parent
        while current is not None:
            if current.type == "class_definition":
                ret.append(cls.get_field("name", current, file_contents))
            current = current.parent
        ret.reverse()
        return ret

    @classmethod
    def get_function_node_by_name(cls, file_contents: str, target_function_name: str):
        parsed_tree = cls._instance.parser.parse(file_contents.encode("utf-8"))
        outer_function_nodes = cls.get_function_nodes(parsed_tree.root_node)
        for function_node in outer_function_nodes:
            function_name = cls.get_func_fullname(file_contents, function_node)
            if function_name == target_function_name:
                return function_node
        return None

    @classmethod
    def remove_comments(cls, file_contents: str):
        code_bytes = file_contents.encode("utf-8")
        parsed_tree = cls._instance.parser.parse(code_bytes)
        to_remove = []

        capture_comments = cls._capture_query_potential_comments(parsed_tree.root_node)
        for string_node in capture_comments.get("string", []):
            if string_node.parent is not None and string_node.parent.type == "expression_statement":
                to_remove.append((string_node.start_byte, string_node.end_byte))
        for comment_node in capture_comments.get("comment", []):
            to_remove.append((comment_node.start_byte, comment_node.end_byte))

        to_remove = sorted(to_remove, key=lambda x: x[0], reverse=True)
        code_bytearray = bytearray(code_bytes)

        for start_byte, end_byte in to_remove:
            code_bytearray[start_byte:end_byte] = b''

        return bytes(code_bytearray).decode()

    @classmethod
    def closest_func_by_name(cls, file_contents: str, line: int, target_function_name: str, function_namedict: dict):
        line -= 1   # start from 0
        if target_function_name not in function_namedict:
            # InstanceLogger().get_logger().warning(
            #     f"Failed to find function with name {target_function_name} in {filepath}")
            return target_function_name

        # 如果对应名字只有一个，直接返回（但是如果有多个类，可能存在同名函数！）
        if len(function_namedict[target_function_name]) == 1:
            target_func_node = list(function_namedict[target_function_name])[0]
        else:
            # （heuristic）如果对应名字找到了多个 func_node：首先判断是否存在包含关系，没有则找离边界最近的
            func_in = [f for f in function_namedict[target_function_name] if line in range(f.start_point[0], f.end_point[0] + 1)]
            if len(func_in):
                target_func_node = func_in[0]
            else:
                func_near = [(line - f.end_point[0] if line > f.end_point[0] else f.start_point[0] - line, f)
                             for f in function_namedict[target_function_name]]
                target_func_node = sorted(func_near, key=lambda x: x[0])[0][1]

        return cls.get_func_fullname(file_contents, target_func_node)

    @classmethod
    def get_sub_funcs(cls, file_contents: str, func_node: Node) -> set[str]:
        ret = set()
        capture_function = cls._capture_query_function(func_node)
        for sub_func_node in capture_function.get("function", []):
            func_name = cls.get_field("name", sub_func_node, file_contents)
            if func_name:
                ret.add(func_name)
        return ret

TreeSitterClient()
