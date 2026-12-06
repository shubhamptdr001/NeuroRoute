from backend.config import MODEL_PRICING

def estimate_cost(tier, input_tokens, output_tokens):
    rates = MODEL_PRICING.get(tier, MODEL_PRICING["small"])
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000

def build_metrics(latency_ms, tier, input_tokens, output_tokens):
    return {
        "latency_ms": round(latency_ms, 2),
        "estimated_cost_usd": round(estimate_cost(tier, input_tokens, output_tokens), 8),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens
    }
