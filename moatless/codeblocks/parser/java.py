import tree_sitter_java as java
from tree_sitter import Language

from moatless.codeblocks.parser.parser import CodeParser, load_language


class JavaParser(CodeParser):
    def __init__(self, **kwargs):
        super().__init__(load_language(java.language(), "java"), **kwargs)
        self.queries = []
        self.queries.extend(self._build_queries("java.scm"))
        self.gpt_queries = []
