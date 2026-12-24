import pytest

# Not a test file, so without this its failed asserts would not show the values.
pytest.register_assert_rewrite("tests.replay")
