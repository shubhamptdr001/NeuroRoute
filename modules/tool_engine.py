import re
import statistics

def run_safe_tool(query: str):
    """Safe deterministic calculator/statistics tool. Never executes arbitrary code."""
    q = query.lower()
    nums = [float(x) for x in re.findall(r"(?<![a-z])[-+]?\d+(?:\.\d+)?", query)]
    if not nums:
        return {"ok": False, "result": None, "detail": "No numeric values found for safe calculation."}

    if "average" in q or "mean" in q:
        result = statistics.mean(nums)
        operation = "mean"
    elif "median" in q:
        result = statistics.median(nums)
        operation = "median"
    elif "standard deviation" in q:
        result = statistics.pstdev(nums) if len(nums) > 1 else 0
        operation = "population standard deviation"
    elif "percentage" in q:
        if len(nums) < 2 or nums[1] == 0:
            return {"ok": False, "result": None, "detail": "Percentage requires two numbers and a non-zero denominator."}
        result = nums[0] / nums[1] * 100
        operation = "percentage"
    elif "sum" in q or "total" in q:
        result = sum(nums)
        operation = "sum"
    elif "multiply" in q or "product" in q:
        result = 1
        for n in nums:
            result *= n
        operation = "product"
    elif "divide" in q:
        if len(nums) < 2 or nums[1] == 0:
            return {"ok": False, "result": None, "detail": "Division requires two numbers and a non-zero divisor."}
        result = nums[0] / nums[1]
        operation = "division"
    else:
        return {"ok": False, "result": None, "detail": "Tool detected but operation is ambiguous. Try average, median, sum, multiply, divide or percentage."}

    return {"ok": True, "result": result, "operation": operation, "detail": f"Computed {operation} from {nums}."}
