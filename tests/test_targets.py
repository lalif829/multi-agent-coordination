import os
import subprocess
import tempfile
import textwrap
import unittest

from coord.targets import TargetCanonicalizer, git_source_at, gold_locations, parse_patch

SOURCE = textwrap.dedent(
    """\
    import os

    LIMIT = 10


    class Paginator:
        def __init__(self, items):
            self.items = items

        @property
        def count(self):
            return len(self.items)

        def page(self, n):
            def helper():
                return n
            return helper()


    def top_level():
        return 1
    """
)
# Line numbers in SOURCE: 1 import, 3 LIMIT, 6 class, 7-8 __init__, 10-12 count (decorator at 10),
# 14-17 page (helper 15-16), 20-21 top_level.

PATCH = """\
diff --git a/pkg/paginator.py b/pkg/paginator.py
--- a/pkg/paginator.py
+++ b/pkg/paginator.py
@@ -1,4 +1,5 @@
 import os
+import sys

 LIMIT = 10

@@ -11,7 +12,7 @@ class Paginator:
     def count(self):
-        return len(self.items)
+        return len(list(self.items))

     def page(self, n):
         def helper():
-                return n
+                return n + 1
             return helper()
diff --git a/pkg/new_module.py b/pkg/new_module.py
new file mode 100644
--- /dev/null
+++ b/pkg/new_module.py
@@ -0,0 +1,2 @@
+def added():
+    pass
"""


def get_source(path):
    return SOURCE if path == "pkg/paginator.py" else None


class ParsePatchTest(unittest.TestCase):
    def test_touched_lines(self):
        changes = parse_patch(PATCH)
        self.assertEqual([c.path for c in changes], ["pkg/paginator.py", "pkg/new_module.py"])
        # Insertion after line 1 anchors at 1; replaced lines 12 and 16.
        self.assertEqual(changes[0].touched_old_lines, {1, 12, 16})
        self.assertTrue(changes[1].is_new_file)


class GoldLocationsTest(unittest.TestCase):
    def test_entities_files_and_module_level(self):
        gold = gold_locations(PATCH, get_source)
        self.assertEqual(gold.files, {"pkg/paginator.py", "pkg/new_module.py"})
        # Nested helper() counts as its own innermost function
        self.assertEqual(gold.entities, {"pkg/paginator.py:Paginator.count", "pkg/paginator.py:Paginator.page.helper"})
        self.assertEqual(gold.module_level_files, {"pkg/paginator.py"})
        self.assertEqual(gold.new_files, {"pkg/new_module.py"})
        self.assertTrue(gold.is_multi_file)

    def test_outermost_function_collapses_nested_defs(self):
        gold = gold_locations(PATCH, get_source, outermost_function=True)
        self.assertEqual(gold.entities, {"pkg/paginator.py:Paginator.count", "pkg/paginator.py:Paginator.page"})

    def test_decorator_line_belongs_to_function(self):
        patch = """\
--- a/pkg/paginator.py
+++ b/pkg/paginator.py
@@ -10,1 +10,1 @@
-    @property
+    @cached_property
"""
        self.assertEqual(gold_locations(patch, get_source).entities, {"pkg/paginator.py:Paginator.count"})

    def test_unreadable_source_falls_back_to_file_level(self):
        patch = PATCH.replace("pkg/paginator.py", "pkg/missing.py")
        gold = gold_locations(patch, get_source)
        self.assertIn("pkg/missing.py", gold.unparsed_files)
        self.assertEqual(gold.entities, set())

    def test_git_source_at(self):
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            run("init", "-q")
            os.makedirs(os.path.join(d, "pkg"))
            with open(os.path.join(d, "pkg", "paginator.py"), "w") as f:
                f.write(SOURCE)
            run("add", ".")
            run("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base")
            commit = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            reader = git_source_at(d, commit)
            self.assertEqual(reader("pkg/paginator.py"), SOURCE)
            self.assertIsNone(reader("pkg/nope.py"))


class CanonicalizerTest(unittest.TestCase):
    KNOWN = [
        "django/db/models/query.py:QuerySet",
        "django/db/models/query.py:QuerySet.filter",
        "django/db/models/query.py:QuerySet._filter_or_exclude",
        "django/db/models/sql/query.py:Query.add_q",
        "django/core/paginator.py:Paginator.__iter__",
        "django/forms/fields.py:CharField.widget_attrs",
        "django/forms/fields.py:IntegerField.widget_attrs",
    ]

    def setUp(self):
        self.c = TargetCanonicalizer(self.KNOWN)

    def check(self, raw, expected, method):
        result = self.c.canonicalize(raw)
        self.assertEqual((result.canonical, result.method), (expected, method), raw)

    def test_forms(self):
        self.check("django/db/models/query.py:QuerySet.filter", "django/db/models/query.py:QuerySet.filter", "exact")
        self.check(" `django/db/models/query.py::QuerySet.filter()` ", "django/db/models/query.py:QuerySet.filter", "normalized")
        self.check("models/query.py:QuerySet.filter", "django/db/models/query.py:QuerySet.filter", "path_suffix")
        self.check("QuerySet._filter_or_exclude", "django/db/models/query.py:QuerySet._filter_or_exclude", "qualname")
        self.check("__iter__", "django/core/paginator.py:Paginator.__iter__", "qualname")
        self.check("django.core.paginator.Paginator.__iter__", "django/core/paginator.py:Paginator.__iter__", "dotted_module")
        self.check("django/forms/fields.py:SomethingNew", "django/forms/fields.py", "file_only")

    def test_ambiguous_and_unknown(self):
        # widget_attrs exists on two classes: refuse to guess
        self.check("widget_attrs", None, "unmatched")
        # query.py exists in two directories: suffix is ambiguous
        self.check("query.py:Query.add_q", None, "unmatched")
        self.check("totally/unknown.py:f", None, "unmatched")
        self.check("", None, "unmatched")


if __name__ == "__main__":
    unittest.main()


class InsertionAndOffsetTest(unittest.TestCase):
    SRC = textwrap.dedent(
        """\
        class A:
            def f(self):
                return 1

        def g():
            return 2
        """
    )

    def gold(self, patch):
        return gold_locations(patch, lambda p: self.SRC)

    def test_new_method_at_class_end_credits_class_and_records_added(self):
        patch = """\
--- a/m.py
+++ b/m.py
@@ -3,3 +3,6 @@ class A:
         return 1
 
+    def h(self):
+        return 3
+
 def g():
"""
        gold = self.gold(patch)
        self.assertEqual(gold.entities, {"m.py:A"})
        self.assertEqual(gold.added_entities, {"m.py:A.h"})

    def test_new_top_level_function_is_module_level(self):
        patch = """\
--- a/m.py
+++ b/m.py
@@ -6,0 +7,2 @@
+def k():
+    pass
"""
        gold = self.gold(patch)
        self.assertEqual((gold.entities, gold.module_level_files, gold.added_entities), (set(), {"m.py"}, {"m.py:k"}))

    def test_statement_added_inside_function(self):
        patch = """\
--- a/m.py
+++ b/m.py
@@ -2,2 +2,3 @@ class A:
     def f(self):
+        x = 0
         return 1
"""
        self.assertEqual(self.gold(patch).entities, {"m.py:A.f"})

    def test_hunk_with_wrong_line_number_is_located_by_context(self):
        patch = """\
--- a/m.py
+++ b/m.py
@@ -1,2 +1,2 @@
 def g():
-    return 2
+    return 3
"""
        gold = self.gold(patch)
        self.assertEqual(gold.entities, {"m.py:g"})
        self.assertEqual(gold.shifted_hunks, 1)

    def test_docstring_and_blank_line_edits_name_no_entity(self):
        src = 'class A:\n    """Doc."""\n\n    def f(self):\n        return 1\n'
        patch = """\
--- a/m.py
+++ b/m.py
@@ -1,3 +1,2 @@
 class A:
-    \"\"\"Doc.\"\"\"
-
+    \"\"\"Better doc.\"\"\"
"""
        self.assertEqual(gold_locations(patch, lambda p: src).entities, set())
