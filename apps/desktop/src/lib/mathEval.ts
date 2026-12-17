/**
 * Safe recursive-descent arithmetic evaluator for studio MathSpinbox inputs
 * (e.g. "1920*2", "3840/3", "(1080-120)/2"). Never uses eval() or Function().
 */
export function evaluateMathExpression(raw: string): number | null {
  const input = raw.replace(/\s+/g, "");
  if (!input || !/^[0-9+\-*/().]+$/.test(input)) {
    return null;
  }

  let pos = 0;

  function peek(): string | undefined {
    return input[pos];
  }

  function parseExpression(): number | null {
    let left = parseTerm();
    if (left === null) return null;

    while (peek() === "+" || peek() === "-") {
      const op = input[pos++];
      const right = parseTerm();
      if (right === null) return null;
      left = op === "+" ? left + right : left - right;
    }
    return left;
  }

  function parseTerm(): number | null {
    let left = parseFactor();
    if (left === null) return null;

    while (peek() === "*" || peek() === "/") {
      const op = input[pos++];
      const right = parseFactor();
      if (right === null) return null;
      if (op === "/") {
        if (right === 0) return null;
        left = left / right;
      } else {
        left = left * right;
      }
    }
    return left;
  }

  function parseFactor(): number | null {
    const ch = peek();
    if (ch === "+") {
      pos++;
      return parseFactor();
    }
    if (ch === "-") {
      pos++;
      const val = parseFactor();
      return val === null ? null : -val;
    }
    if (ch === "(") {
      pos++;
      const val = parseExpression();
      if (val === null || peek() !== ")") return null;
      pos++;
      return val;
    }
    return parseNumber();
  }

  function parseNumber(): number | null {
    const start = pos;
    let hasDot = false;
    while (pos < input.length) {
      const ch = input[pos];
      if (ch >= "0" && ch <= "9") {
        pos++;
      } else if (ch === "." && !hasDot) {
        hasDot = true;
        pos++;
      } else {
        break;
      }
    }
    if (pos === start) return null;
    const num = Number(input.slice(start, pos));
    return Number.isFinite(num) ? num : null;
  }

  const result = parseExpression();
  if (result === null || pos !== input.length || !Number.isFinite(result)) {
    return null;
  }
  return result;
}
