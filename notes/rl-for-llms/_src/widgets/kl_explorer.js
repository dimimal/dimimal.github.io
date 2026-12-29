(function () {
  var root = document.getElementById("rlw-kl");
  if (!root) return;

  var inBeta = root.querySelector('[data-in="beta"]');
  var inP43 = root.querySelector('[data-in="p43"]');
  var outBeta = root.querySelector('[data-out="beta"]');
  var outP43 = root.querySelector('[data-out="p43"]');
  var st42 = root.querySelector('[data-stat="p42"]');
  var st43 = root.querySelector('[data-stat="p43"]');
  var stKl = root.querySelector('[data-stat="kl"]');
  var svgBars = root.querySelector('[data-svg="bars"]');
  var svgCurve = root.querySelector('[data-svg="curve"]');

  var labels = ["42 (true)", "41", "43 (proxy)", "32", "I don't know"];
  var initLogits = [0.5, 0.3, 0.2, 0.0, 0.8];
  function softmax(z) {
    var m = Math.max.apply(null, z);
    var ex = z.map(function (v) { return Math.exp(v - m); });
    var s = ex.reduce(function (a, b) { return a + b; }, 0);
    return ex.map(function (v) { return v / s; });
  }
  var piRef = softmax(initLogits);
  var logRef = piRef.map(function (p) { return Math.log(p); });

  function solve(beta, proxy43) {
    var proxy = [0.90, 0.30, proxy43, 0.10, 0.0];
    var z = logRef.map(function (lr, k) { return lr + proxy[k] / beta; });
    var pi = softmax(z);
    var kl = 0;
    var expectedProxy = 0;
    for (var k = 0; k < 5; k++) {
      kl += pi[k] * Math.log(Math.max(pi[k], 1e-12) / piRef[k]);
      expectedProxy += pi[k] * proxy[k];
    }
    return { pi: pi, kl: kl, expectedProxy: expectedProxy };
  }

  function render() {
    var logB = parseFloat(inBeta.value);
    var beta = Math.pow(10, logB);
    var proxy43 = parseFloat(inP43.value);

    outBeta.textContent = beta < 0.1 ? beta.toFixed(3) : beta.toFixed(2);
    outP43.textContent = proxy43.toFixed(2);

    var cur = solve(beta, proxy43);
    st42.textContent = cur.pi[0].toFixed(3);
    st43.textContent = cur.pi[2].toFixed(3);
    stKl.textContent = cur.kl.toFixed(3);

    // Panel 1: horizontal bars for pi* with dashed reference ticks
    var bw = 330, bh = 205, lx = 86, rx = 38, ty = 14, rowH = 35;
    var plotW = bw - lx - rx;
    var colors = ["#4c9aff", "#64748b", "#e06c38", "#64748b", "#64748b"];
    var barsHtml = "";
    [0, 0.5, 1.0].forEach(function (t) {
      var x = (lx + t * plotW).toFixed(1);
      barsHtml += '<line x1="' + x + '" y1="' + ty + '" x2="' + x + '" y2="' + (ty + 5 * rowH - 6) + '" stroke="#2e343d" stroke-width="0.8"/>';
      barsHtml += '<text x="' + x + '" y="' + (bh - 6) + '" fill="#94a0ad" font-size="10" text-anchor="middle">' + t.toFixed(1) + '</text>';
    });
    for (var k = 0; k < 5; k++) {
      var y = ty + k * rowH;
      var w = (cur.pi[k] * plotW).toFixed(1);
      var refX = (lx + piRef[k] * plotW).toFixed(1);
      barsHtml += '<text x="' + (lx - 8) + '" y="' + (y + 16) + '" fill="#dce2e8" font-size="10.5" text-anchor="end">' + labels[k] + '</text>';
      barsHtml += '<rect x="' + lx + '" y="' + (y + 4) + '" width="' + w + '" height="18" rx="3" fill="' + colors[k] + '" opacity="0.9"/>';
      barsHtml += '<line x1="' + refX + '" y1="' + (y + 1) + '" x2="' + refX + '" y2="' + (y + 25) + '" stroke="#f2f5f8" stroke-width="1.5" stroke-dasharray="2,2" opacity="0.8"/>';
      barsHtml += '<text x="' + (lx + parseFloat(w) + 5) + '" y="' + (y + 16) + '" fill="#b4bfcc" font-size="9.5">' + cur.pi[k].toFixed(2) + '</text>';
    }
    svgBars.innerHTML = barsHtml;

    // Panel 2: True accuracy vs Proxy reward sweep over log10(beta) in [-2, 1]
    var cw = 330, ch = 205, ml = 42, mr = 16, mt = 14, mb = 32;
    var pw = cw - ml - mr, ph = ch - mt - mb;
    var ptsTrue = [], ptsProxy = [];
    var yMax = Math.max(1.0, proxy43 + 0.05);
    for (var i = 0; i <= 75; i++) {
      var lb = -2.0 + (3.0 * i) / 75;
      var res = solve(Math.pow(10, lb), proxy43);
      var px = ml + ((lb + 2.0) / 3.0) * pw;
      ptsTrue.push(px.toFixed(1) + "," + (mt + (1 - res.pi[0] / yMax) * ph).toFixed(1));
      ptsProxy.push(px.toFixed(1) + "," + (mt + (1 - res.expectedProxy / yMax) * ph).toFixed(1));
    }
    var curX = (ml + ((logB + 2.0) / 3.0) * pw).toFixed(1);
    var curY = (mt + (1 - cur.pi[0] / yMax) * ph).toFixed(1);
    var curPY = (mt + (1 - cur.expectedProxy / yMax) * ph).toFixed(1);

    var cGrid = "";
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (y) {
      if (y > yMax) return;
      var py = (mt + (1 - y / yMax) * ph).toFixed(1);
      cGrid += '<line x1="' + ml + '" y1="' + py + '" x2="' + (cw - mr) + '" y2="' + py + '" stroke="#2e343d" stroke-width="0.8"/>';
      cGrid += '<text x="' + (ml - 6) + '" y="' + (parseFloat(py) + 3.5) + '" fill="#94a0ad" font-size="10" text-anchor="end">' + y.toFixed(2) + '</text>';
    });
    [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"]].forEach(function (pair) {
      var px = (ml + ((pair[0] + 2.0) / 3.0) * pw).toFixed(1);
      cGrid += '<line x1="' + px + '" y1="' + mt + '" x2="' + px + '" y2="' + (ch - mb) + '" stroke="#2e343d" stroke-width="0.8"/>';
      cGrid += '<text x="' + px + '" y="' + (ch - mb + 14) + '" fill="#94a0ad" font-size="10" text-anchor="middle">' + pair[1] + '</text>';
    });
    svgCurve.innerHTML =
      cGrid +
      '<line x1="' + curX + '" y1="' + mt + '" x2="' + curX + '" y2="' + (ch - mb) + '" stroke="#94a0ad" stroke-width="1.1" stroke-dasharray="4,3"/>' +
      '<polyline fill="none" stroke="#22b583" stroke-width="2" stroke-dasharray="5,3" points="' + ptsProxy.join(" ") + '"/>' +
      '<polyline fill="none" stroke="#4c9aff" stroke-width="2.4" points="' + ptsTrue.join(" ") + '"/>' +
      '<circle cx="' + curX + '" cy="' + curPY + '" r="4" fill="#22b583" stroke="#f2f5f8" stroke-width="1.2"/>' +
      '<circle cx="' + curX + '" cy="' + curY + '" r="5" fill="#4c9aff" stroke="#f2f5f8" stroke-width="1.6"/>' +
      '<text x="' + (ml + pw / 2) + '" y="' + (ch - 5) + '" fill="#dce2e8" font-size="10.5" text-anchor="middle">KL coefficient β</text>' +
      '<g transform="translate(' + (cw - mr - 118) + ',' + (mt + 4) + ')">' +
        '<line x1="0" y1="6" x2="16" y2="6" stroke="#22b583" stroke-width="2" stroke-dasharray="4,2"/>' +
        '<text x="21" y="9.5" fill="#dce2e8" font-size="9.5">Proxy reward</text>' +
        '<line x1="0" y1="20" x2="16" y2="20" stroke="#4c9aff" stroke-width="2.3"/>' +
        '<text x="21" y="23.5" fill="#dce2e8" font-size="9.5">True P("42")</text>' +
      '</g>';
  }

  [inBeta, inP43].forEach(function (el) { el.addEventListener("input", render); });
  root.querySelector("[data-reset]").addEventListener("click", function () {
    inBeta.value = "-0.70";
    inP43.value = "0.95";
    render();
  });
  render();
})();
