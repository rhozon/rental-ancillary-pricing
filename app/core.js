/* Calculations the rental add-on pricing page runs in the browser, kept apart from the drawing so
   tests/test_app.py can check them against Python: test length, the booking-pace alarm, and reading
   the profit curve at any price. */
(function (glob) {
  "use strict";
  var Z = 1.96 + 0.84; // 5% two-sided test, 80% power

  /* Days of traffic for the A/B to detect an elasticity change of `mde`. The standard error falls with
     the square root of the offers seen; CUPED removes `saved` of the variance. */
  function daysToConclude(ref, perDay, mde, cuped) {
    var v = Math.pow(Z * ref.se / mde, 2) * ref.days * ref.perDay / perDay;
    return cuped ? v * (1 - ref.saved) : v;
  }

  /* A switchback randomises whole store-weeks, so offers in the same store-week count less:
     design effect 1 + (m - 1) * rho, m offers per store-week at this traffic. */
  function designEffect(rho, m) { return 1 + (m - 1) * rho; }

  function switchbackDays(ref, perDay, mde, rho, m0) {
    var m = m0 * perDay / ref.perDay;
    return daysToConclude(ref, perDay, mde, false) * designEffect(rho, m);
  }

  /* business.alarms: alarm on the pickup day where `run` consecutive days exceed `ratio`, dated `lead`
     days before pickup. Days with no expected value break the streak. */
  function alarms(series, ratio, run, lead) {
    var out = [], streak = 0;
    for (var i = 0; i < series.length; i++) {
      var r = series[i].ratio;
      streak = (r !== null && r > ratio) ? streak + 1 : 0;
      if (streak === run) {
        var p = new Date(series[i].pickup_date + "T00:00:00Z");
        var a = new Date(p.getTime() - lead * 86400000);
        out.push({ pickup_date: series[i].pickup_date, alarm_date: a.toISOString().slice(0, 10), ratio: r });
      }
    }
    return out;
  }

  function shiftDays(iso, d) {
    return new Date(new Date(iso + "T00:00:00Z").getTime() + d * 86400000).toISOString().slice(0, 10);
  }

  /* First alarm for a pickup inside the surge, and alarms more than a week away from it. */
  function scoreAlarms(list, start, end) {
    var lo = shiftDays(start, -7), hi = shiftDays(end, 7), first = null, firstPickup = null, falses = 0;
    list.forEach(function (a) {
      if (a.pickup_date >= start && a.pickup_date <= end) {
        if (first === null || a.alarm_date < first) { first = a.alarm_date; firstPickup = a.pickup_date; }
      } else if (a.pickup_date < lo || a.pickup_date > hi) falses++;
    });
    return { first: first, firstPickup: firstPickup, falseAlarms: falses };
  }

  /* Linear reading of a curve tabulated on a grid of price factors. */
  function at(curve, f, key) {
    if (f <= curve[0].factor) return curve[0][key];
    for (var i = 1; i < curve.length; i++) {
      if (f <= curve[i].factor) {
        var a = curve[i - 1], b = curve[i], w = (f - a.factor) / (b.factor - a.factor);
        return a[key] + w * (b[key] - a[key]);
      }
    }
    return curve[curve.length - 1][key];
  }

  var api = { daysToConclude: daysToConclude, designEffect: designEffect, switchbackDays: switchbackDays,
    alarms: alarms, scoreAlarms: scoreAlarms, at: at, Z: Z };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else glob.RAP = api;
})(this);
