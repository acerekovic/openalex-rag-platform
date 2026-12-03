from src.evaluation.runner import _estimated_cost_usd


def test_cost_estimate_uses_explicit_rates_and_token_estimates() -> None:
    result = _estimated_cost_usd(
        input_text="x" * 400,
        output_text="y" * 80,
        input_rate=2.0,
        output_rate=4.0,
    )

    assert result["input_tokens_estimate"] == 100
    assert result["output_tokens_estimate"] == 20
    assert result["estimated_cost_usd"] == 0.00028
