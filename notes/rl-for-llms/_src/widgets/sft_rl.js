(function () {
  var root = document.getElementById("rlw-sft-rl");
  if (!root) return;

  var inP0 = root.querySelector('[data-in="p0"]');
  var inDemo = root.querySelector('[data-in="demo"]');
  var inLr = root.querySelector('[data-in="lr"]');
  var outP0 = root.querySelector('[data-out="p0"]');
  var outDemo = root.querySelector('[data-out="demo"]');
  var outLr = root.querySelector('[data-out="lr"]');
  var stSft = root.querySelector('[data-stat="sft"]');
  var stRl = root.querySelector('[data-stat="rl"]');
  var stSteps = root.querySelector('[data-stat="steps90"]');
  var svg = root.querySelector("svg");

  var restLogits = [0.3, 0.2, 0.0, 0.8];
  function softmax(z) {
    var m = Math.max.apply(null, z);
    var ex = z.map(function (v) { return Math.exp(v - m); });
    var s = ex.reduce(function (a, b) { return a + b; }, 0);
    return ex.map(function (v) { return v / s; });
  }
  var restBase = softmax(restLogits);

  function simulate(p0, demoAcc, lr) {
    var steps = 300;
    var probs0 = [p0].concat(restBase.map(function (v) { return v * (1 - p0); }));
    var zSft = probs0.map(function (v) { return Math.log(Math.max(v, 1e-12)); });
    var zRl = zSft.slice();
    var q = [
      demoAcc,
      (1 - demoAcc) * 0.5,
      (1 - demoAcc) * 0.375,
      (1 - demoAcc) * 0.125,
      0.0
    ];
    var cSft = [], cRl = [];
    for (var t = 0; t < steps; t++) {
      var ps = softmax(zSft);
      var pr = softmax(zRl);
      cSft.push(ps[0]);
      cRl.push(pr[0]);
      for (var k = 0; k < 5; k++) {
        zSft[k] -= lr * (ps[k] - q[k]);
        zRl[k] -= lr * (-pr[0] * ((k === 0 ? 1 : 0) - pr[k]));
      }
    }
    cSft.push(softmax(zSft)[0]);
    cRl.push(softmax(zRl)[0]);
    return { sft: cSft, rl: cRl };
  }

  function render() {
    var p0 = Math.pow(10, parseFloat(inP0.value));
    var demoAcc = parseFloat(inDemo.value);
    var lr = parseFloat(inLr.value);

    outP0.textContent = p0 < 0.01 ? p0.toFixed(4) : p0.toFixed(3);
    outDemo.textContent = demoAcc.toFixed(2);
    outLr.textContent = lr.toFixed(2);

    var res = simulate(p0, demoAcc, lr);
    var finalSft = res.sft[res.sft.length - 1];
    var finalRl = res.rl[res.rl.length - 1];
    var hit90 = res.rl.findIndex(function (v) { return v >= 0.90; });

    stSft.textContent = finalSft.toFixed(3);
    stRl.textContent = finalRl.toFixed(3);
    stSteps.textContent = hit90 >= 0 ? String(hit90) : "> 300 (stalled)";
    stSteps.style.color = hit90 >= 0 ? "#22b583" : "#d99b26";

    var W = 680, H = 250, ml = 52, mr = 22, mt = 18, mb = 38;
    var pw = W - ml - mr, ph = H - mt - mb;
    var sx = function (i) { return ml + (i / 300) * pw; };
    var sy = function (v) { return mt + (1 - v) * ph; };

    var grid = "";
    [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(function (y) {
      var py = sy(y).toFixed(1);
      grid += '<line x1="' + ml + '" y1="' + py + '" x2="' + (W - mr) + '" y2="' + py + '" stroke="#2e343d" stroke-width="0.8"/>';
      grid += '<text x="' + (ml - 8) + '" y="' + (parseFloat(py) + 3.5) + '" fill="#94a0ad" font-size="10.5" text-anchor="end">' + y.toFixed(1) + '</text>';
    });
    [0, 50, 100, 150, 200, 250, 300].forEach(function (x) {
      var px = (ml + (x / 300) * pw).toFixed(1);
      grid += '<line x1="' + px + '" y1="' + mt + '" x2="' + px + '" y2="' + (H - mb) + '" stroke="#2e343d" stroke-width="0.8"/>';
      grid += '<text x="' + px + '" y="' + (H - mb + 16) + '" fill="#94a0ad" font-size="10.5" text-anchor="middle">' + x + '</text>';
    });

    function poly(arr) {
      return arr.map(function (v, i) { return sx(i).toFixed(1) + "," + sy(v).toFixed(1); }).join(" ");
    }
    var demoY = sy(demoAcc).toFixed(1);
    svg.innerHTML =
      grid +
      '<line x1="' + ml + '" y1="' + demoY + '" x2="' + (W - mr) + '" y2="' + demoY + '" stroke="#94a0ad" stroke-width="1.2" stroke-dasharray="5,4"/>' +
      '<text x="' + (W - mr - 4) + '" y="' + (parseFloat(demoY) - 5) + '" fill="#94a0ad" font-size="10.5" text-anchor="end">demonstrator (' + demoAcc.toFixed(2) + ')</text>' +
      '<polyline fill="none" stroke="#4c9aff" stroke-width="2.5" points="' + poly(res.sft) + '"/>' +
      '<polyline fill="none" stroke="#e06c38" stroke-width="2.5" points="' + poly(res.rl) + '"/>' +
      '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) + '" fill="#dce2e8" font-size="11" text-anchor="middle">training step</text>' +
      '<text transform="translate(15,' + (mt + ph / 2) + ') rotate(-90)" fill="#dce2e8" font-size="11" text-anchor="middle">P(correct answer)</text>' +
      '<g transform="translate(' + (W - mr - 172) + ',' + (H - mb - 42) + ')">' +
        '<line x1="0" y1="7" x2="20" y2="7" stroke="#4c9aff" stroke-width="2.5"/>' +
        '<text x="27" y="11" fill="#dce2e8" font-size="11">SFT (imitation)</text>' +
        '<line x1="0" y1="25" x2="20" y2="25" stroke="#e06c38" stroke-width="2.5"/>' +
        '<text x="27" y="29" fill="#dce2e8" font-size="11">RL (verifier reward)</text>' +
      '</g>';
  }

  [inP0, inDemo, inLr].forEach(function (el) { el.addEventListener("input", render); });
  root.querySelector("[data-reset]").addEventListener("click", function () {
    inP0.value = "-1.30";
    inDemo.value = "0.60";
    inLr.value = "0.50";
    render();
  });
  render();
})();
