import ast
import math
import itertools
import multiprocessing as mp
import operator
import re
from fractions import Fraction
import numpy as np
from llm_client import chat_json, LLMError

# Maximum run time, in seconds, for the model-written code
CODE_TIMEOUT_SECONDS = 10

ALLOWED_MODULES = {"math", "fractions", "numpy", "itertools", "functools"}

# NOTE: This restricted environment only stops the model from accidentally touching the
# file system, network, etc. It is NOT a real security boundary (it can be escaped, e.g.
# via ().__class__.__subclasses__()). Meant for local use, not for running untrusted code.


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    # For submodules such as "numpy.linalg", check the first part
    if level == 0 and name.split(".")[0] in ALLOWED_MODULES:
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"Module not allowed: {name}")


SAFE_BUILTINS = {
    "__import__": safe_import,
    "abs": abs, "round": round, "sum": sum, "len": len, "range": range,
    "float": float, "int": int, "min": min, "max": max, "pow": pow,
    "divmod": divmod, "list": list, "tuple": tuple, "dict": dict, "set": set,
    "sorted": sorted, "reversed": reversed, "enumerate": enumerate, "zip": zip,
    "map": map, "filter": filter, "all": all, "any": any, "bool": bool,
    "str": str, "isinstance": isinstance, "print": print,
    "Exception": Exception, "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _execute_in_child(code: str, queue) -> None:
    """Runs in a separate process so an infinite loop cannot freeze the main program."""
    safe_globals = {
        "__builtins__": dict(SAFE_BUILTINS),
        "math": math,
        "Fraction": Fraction,
        "np": np,
        "itertools": itertools
    }
    try:
        # A single dict, so functions defined in the code can see top-level names
        exec(code, safe_globals)
        if "ans" not in safe_globals:
            queue.put(("error", "The code ran but did not define the variable 'ans'."))
        else:
            queue.put(("ok", str(safe_globals["ans"])))
    except BaseException as e:
        queue.put(("error", f"{type(e).__name__}: {e}"))


def run_code_with_timeout(code: str, timeout: float = CODE_TIMEOUT_SECONDS) -> tuple[str, str]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_execute_in_child, args=(code, queue), daemon=True)
    proc.start()
    try:
        return queue.get(timeout=timeout)
    except Exception:
        return ("error", f"The code did not finish in {timeout} seconds (possible infinite loop) and was stopped.")
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=2)


# If the model's code fails, it is asked once more with the error message
CODE_ATTEMPTS = 2


def compute_answer_with_python(question: str) -> dict:
    system_prompt = (
        "You are a Python math solver. Write a minimal Python script to compute "
        "the exact numerical answer to the given math question. "
        "Compute the answer step by step from the numbers given in the question; "
        "do NOT just assign a precomputed final number. "
        "You may use 'math', 'Fraction', 'np' and 'itertools' (already imported). "
        "Store the final numerical result in a variable named 'ans'. "
        "Respond ONLY with a JSON object: {'code': '...'}"
    )
    user_prompt = f"Question: {question}"

    result = {"success": False, "code": "", "error": "", "python_answer": None, "attempts": 0}
    for attempt in range(1, CODE_ATTEMPTS + 1):
        result["attempts"] = attempt
        try:
            data = chat_json(system_prompt, user_prompt, role="coder",
                             temperature=0.1, required_keys=("code",), purpose="verify_code")
        except LLMError as e:
            result.update(code="", error=str(e))
            return result  # The model gave no code at all; a retry would cost the same

        code = str(data.get("code", ""))
        status, value = run_code_with_timeout(code)
        if status == "ok":
            return {"success": True, "code": code, "python_answer": value, "attempts": attempt}
        result.update(code=code, error=value)

        if attempt < CODE_ATTEMPTS:
            print(f" -> Python code failed ({value}); asking for corrected code...")
            user_prompt = (
                f"Question: {question}\n\n"
                f"Your previous code:\n{code}\n\n"
                f"It failed with this error:\n{value}\n\n"
                "Write corrected code. Remember: plain Python, real newlines, result in 'ans'."
            )
    return result


# ---------------------------------------------------------------------------
# Converting answers to numbers and comparing them in code
# ---------------------------------------------------------------------------

_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCS = {"sqrt": math.sqrt, "exp": math.exp, "ln": math.log, "log": math.log}
_CONSTS = {"pi": math.pi, "e": math.e}

# Minimum significant digits for a decimal to be treated as rounded (and get a rounding tolerance)
MIN_SIGNIFICANT_FOR_ROUNDING = 3


def _eval_arithmetic(node):
    if isinstance(node, ast.Expression):
        return _eval_arithmetic(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_arithmetic(node.left), _eval_arithmetic(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval_arithmetic(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and len(node.args) == 1):
        return _FUNCS[node.func.id](_eval_arithmetic(node.args[0]))
    raise ValueError("Unsupported expression")


def parse_number(text) -> tuple[float, int | None] | None:
    """
    Converts answers such as '13/51', '0.2549', '13/51 ≈ 0.2549', 'P = 1/4', '25%',
    '\\frac{1}{4}', '2*sqrt(3)' to a number. Returns (value, decimal places shown or None),
    or None if it cannot be converted.
    """
    if text is None:
        return None
    s = str(text).strip().replace("$", "").replace("\\left", "").replace("\\right", "")
    s = re.split(r"≈|~|\\approx", s)[0]       # "13/51 ≈ 0.25" -> "13/51"
    s = s.split("=")[-1]                      # "P(A|B) = 1/4" -> "1/4"
    # Nested braces (\\frac{4}{5(e^{4}-e^{3.2})}): rewrite inside-out until nothing changes
    previous = None
    while previous != s:
        previous = s
        s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s)
        s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("×", "*").replace("·", "*")
    s = s.replace("^", "**").replace(",", "").strip().rstrip(".")
    # Implicit multiplication: "2sqrt(3)", "3pi", "2(1+x)", "(1+2)(3)" -> insert "*".
    # An "e" after a digit is skipped so scientific notation like "1e-5" stays intact.
    s = re.sub(r"(?<=[\d)])\s*(?=sqrt|exp|ln|log|pi|\(|e(?![-+]?\d))", "*", s)
    percent = s.endswith("%")
    s = s.rstrip("%").strip()
    if not s:
        return None
    try:
        value = _eval_arithmetic(ast.parse(s, mode="eval"))
    except Exception:
        return None
    if percent:
        value /= 100
    decimals = None
    match = re.fullmatch(r"-?(\d+)\.(\d+)", s)
    if match and not percent:
        significant = len((match.group(1) + match.group(2)).lstrip("0"))
        # Only decimals with at least 3 significant digits count as rounded,
        # so a rough answer like 0.3 does not match 0.2549.
        if significant >= MIN_SIGNIFICANT_FOR_ROUNDING:
            decimals = len(match.group(2))
    return value, decimals


def answers_match(proposed, computed) -> bool | None:
    """True/False: the answers were compared. None: at least one could not be converted."""
    a, b = parse_number(proposed), parse_number(computed)
    if a is None or b is None:
        return None
    (va, da), (vb, db) = a, b
    tol = max(1e-6, 1e-3 * max(abs(va), abs(vb)))
    # If one is a rounded decimal (e.g. 0.25), matching to that many places is enough
    for d in (da, db):
        if d is not None:
            tol = max(tol, 0.5 * 10 ** -d + 1e-12)
    return math.isclose(va, vb, rel_tol=0, abs_tol=tol)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def verify_question(question: str, solution: str, final_answer: str) -> dict:
    print("Verifying (Python calculation + critic check)...")
    py_check = compute_answer_with_python(question)

    # Without a working Python check the critic's word alone is not enough: the local model's
    # critic once approved a wrong answer while contradicting itself. Skip it and reject.
    if not py_check.get("success"):
        return {
            "is_valid": False,
            "llm_is_valid": None,
            "numeric_match": None,
            "issues": (f"The answer could not be checked with Python in {py_check.get('attempts', 0)} "
                       f"attempt(s) ({py_check.get('error')}); the question is rejected."),
            "corrected_answer": None,
            "python_check": py_check,
        }

    critic_system = (
        "You are a strict university mathematics grader. "
        "Check if the proposed solution and final answer are mathematically valid and consistent "
        "with the independent Python calculation (if available). "
        "Respond ONLY with a JSON object containing these exact keys: "
        "'is_valid' (boolean), 'issues' (string, 'None' if valid), 'corrected_answer' (string)."
    )

    critic_user = (
        f"Question:\n{question}\n\n"
        f"Proposed Solution:\n{solution}\n\n"
        f"Proposed Final Answer: {final_answer}\n\n"
        f"Independent Python Calculation Result: {py_check.get('python_answer')}\n"
        f"Python Code Used:\n{py_check.get('code')}"
    )

    try:
        verdict = chat_json(critic_system, critic_user, role="general", temperature=0.1,
                            required_keys=("is_valid",), purpose="verify_critic")
    except LLMError as e:
        verdict = {"is_valid": False, "issues": f"The critic gave no answer: {e}",
                   "corrected_answer": None}

    llm_is_valid = _as_bool(verdict.get("is_valid"))

    # Besides the critic's verdict, the Python result is compared with the final answer IN CODE
    numeric_match = answers_match(final_answer, py_check.get("python_answer"))

    issues = verdict.get("issues")
    if numeric_match is False:
        mismatch = (f"The final answer ({final_answer}) does not match the Python result "
                    f"({py_check.get('python_answer')}).")
        issues = mismatch if not issues or str(issues).strip().lower() == "none" else f"{issues} | {mismatch}"

    verdict["llm_is_valid"] = llm_is_valid
    verdict["numeric_match"] = numeric_match
    # A numeric mismatch makes the question invalid even if the critic approved it
    verdict["is_valid"] = llm_is_valid and numeric_match is not False
    verdict["issues"] = issues
    verdict["python_check"] = py_check
    return verdict
