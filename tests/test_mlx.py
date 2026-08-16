import numpy as np
import pytest


mx = pytest.importorskip("mlx.core")


def test_rope_matches_reference_split_layout():
    from needle.model.mlx import _apply_rope

    x_np = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4) / 10
    cos_np = np.array([[1.0, 0.5], [0.8, 0.3], [0.6, 0.1]], np.float32)
    sin_np = np.sqrt(1 - cos_np ** 2)
    rotation = np.zeros((4, 4), np.float32)
    rotation[:2, 2:] = np.eye(2)
    rotation[2:, :2] = -np.eye(2)

    actual = _apply_rope(mx.array(x_np), mx.array(cos_np), mx.array(sin_np),
                         mx.array(rotation))
    mx.eval(actual)
    x1, x2 = x_np[..., :2], x_np[..., 2:]
    expected = np.concatenate(
        (x1 * cos_np[None, None] - x2 * sin_np[None, None],
         x2 * cos_np[None, None] + x1 * sin_np[None, None]), axis=-1)
    np.testing.assert_allclose(np.array(actual), expected, rtol=1e-6, atol=1e-6)


def test_large_catalogue_retrieval_keeps_relevant_tool():
    from needle.model.mlx import MLXNeedle
    from run_mlx_examples import EXAMPLES

    example = next(item for item in EXAMPLES if item["key"] == "crowded")
    selected = MLXNeedle._retrieve_tools(example["tools"], example["query"])
    assert len(selected) == 5
    assert "open_blinds" in [item["name"] for item in selected]


def test_schema_constraint_rejects_unknown_or_duplicate_key_after_enum():
    from needle.model.constrained import SchemaConstraint

    constraint = SchemaConstraint.__new__(SchemaConstraint)
    constraint.current_name = "classify_sentiment"
    constraint.keys = {"classify_sentiment": ["sentiment"]}
    constraint.used_keys = {"sentiment"}
    assert constraint._valid_argument_continuation("}}]")
    assert not constraint._valid_argument_continuation(',"intent"')


def test_web_example_inventory_and_strict_validation():
    from run_mlx_examples import EXAMPLES, validate

    assert len(EXAMPLES) == 13
    assert {item["key"] for item in EXAMPLES} == {
        "home", "robot", "gallery", "device", "email", "currency",
        "document", "sentiment", "crowded", "repeat", "array", "flight",
        "refuse",
    }
    sentiment = next(item for item in EXAMPLES if item["key"] == "sentiment")
    ok, error = validate(sentiment, [{
        "name": "classify_sentiment",
        "arguments": {"sentiment": "negative", "undeclared": True},
    }])
    assert not ok
    assert "undeclared arguments" in error
