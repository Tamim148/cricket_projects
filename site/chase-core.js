// The browser copy of solve() in chase.py. test_chase.py checks that the two agree.
const MAX_NEEDED = 300;
const cell = (left, lost, needed) => (left * 11 + lost) * (MAX_NEEDED + 1) + needed;

// Chance of each outcome of the next ball: a softmax over intercept + coefficients * features.
function nextBall(model, left, lost, needed) {
  const l = left / 120, w = lost / 10, rate = Math.min(needed / left, 3), era = model.recent / 200;
  const x = [l, w, rate, era, l * l, w * w, rate * rate, w * l, rate * w, rate * l];
  const { intercept, coef } = model.next_ball;
  const e = intercept.map((start, k) => Math.exp(x.reduce((sum, v, i) => sum + v * coef[k][i], start)));
  const total = e.reduce((a, b) => a + b);
  return e.map(v => v / total);
}

// Win chance for every situation, working back from the last ball.
function solveChase(model) {
  const win = new Float64Array(121 * 11 * (MAX_NEEDED + 1));
  for (let left = 0; left <= 120; left++) {
    for (let lost = 0; lost <= 10; lost++) {
      win[cell(left, lost, 0)] = 1;
      if (left === 0 || lost === 10) { win[cell(left, lost, 1)] = 0.5; continue; }
      for (let needed = 1; needed <= MAX_NEEDED; needed++) {
        const p = nextBall(model, left, lost, needed);
        let sum = 0;
        model.outcomes.forEach(([, runs, out, usesBall], k) => {
          sum += p[k] * win[cell(usesBall ? left - 1 : left, lost + out, Math.max(needed - runs, 0))];
        });
        win[cell(left, lost, needed)] = sum;
      }
    }
  }
  return win;
}

// The final answer: finished chases and the last ball are exact, everything else is calibrated.
function winChance(model, win, left, lost, needed) {
  const raw = win[cell(left, lost, needed)];
  if (needed === 0 || left <= 1 || lost === 10) return raw;
  const p = Math.min(Math.max(raw, 1e-6), 1 - 1e-6), z = Math.log(p / (1 - p)), ahead = Math.sqrt(left / 120);
  const [start, a, b, c] = model.calibration;
  return 1 / (1 + Math.exp(-(start + a * z + b * z * ahead + c * ahead)));
}
