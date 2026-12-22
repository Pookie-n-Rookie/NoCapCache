import csv
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import build_dashboard as bd  # noqa: E402


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


class BurstTests(unittest.TestCase):
    def test_median_over_repetitions_for_each_load_and_setting(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.csv")
            head = "load,rep,conflation,offered_per_s,dropped_pct,lat_p50_ns,lat_p99_ns,lat_p999_ns,lat_max_ns,stale_answers_pct,mean_unreflected,max_unreflected,run_s,schedule_s\n"
            rows = "".join(f"0.50,{i},off,1,0,{p50},{p99},0,0,{st},0,0,1,1\n" for i, (p50, p99, st) in enumerate([(10, 100, 50), (30, 300, 70), (20, 900, 60)]))
            rows += "0.50,0,on,1,33,5,50,0,0,7,0,0,1,1\n1.00,0,off,1,0,1,2,0,0,3,0,0,1,1\n"
            write(p, head + rows)
            out = bd.read_burst(p)
        self.assertEqual([(r["load"], r["conflation"]) for r in out], [(0.5, "off"), (0.5, "on"), (1.0, "off")])  # by load, off before on
        off = next(r for r in out if r["load"] == 0.5 and r["conflation"] == "off")
        self.assertEqual((off["p50_ns"], off["p99_ns"], off["stale_pct"], off["reps"]), (20, 300, 60, 3))  # medians, not means
        on = next(r for r in out if r["load"] == 0.5 and r["conflation"] == "on")
        self.assertEqual((on["dropped_pct"], on["p99_ns"]), (33, 50))


class CliffAndStatsTests(unittest.TestCase):
    def test_cliff_columns_are_kept_apart(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.csv")
            write(p, "pattern,method,instruments,bytes_per_instrument,total_mib,p50_ns,p99_ns,p999_ns,mean_ns,msteps_per_s\n"
                     "rr,fp32,8,65536,0.5,111,222,333,1,1\n")
            out = bd.read_cliff(p)
        self.assertEqual(out, [{"pattern": "rr", "method": "fp32", "instruments": 8, "p50_ns": 111.0, "p99_ns": 222.0}])

    def test_headline_numbers_use_the_load_closest_to_full_capacity_not_above_it(self):
        mem = [{"kv_heads": 4, "format": "fp32", "bytes": 1000}, {"kv_heads": 1, "format": "int8", "bytes": 100}]
        cliff = [{"pattern": "rr", "method": "fp32", "instruments": n, "p50_ns": 1000.0 * n, "p99_ns": 0.0} for n in (1, 128)]
        burst = []
        for load, off99, on99, so, sn in ((0.5, 10e6, 1e5, 50, 5), (1.0, 20e6, 2e5, 80, 8), (1.3, 90e6, 9e5, 99, 9)):
            burst.append({"load": load, "conflation": "off", "p99_ns": off99, "stale_pct": so, "p50_ns": 0, "dropped_pct": 0, "reps": 1})
            burst.append({"load": load, "conflation": "on", "p99_ns": on99, "stale_pct": sn, "p50_ns": 0, "dropped_pct": 0, "reps": 1})
        st = bd.headline_stats(mem, cliff, burst)
        self.assertEqual(st[0][0], "100 B")
        self.assertIn("10.0x", st[0][1])
        self.assertEqual(st[4][0], "20.0 ms to 200.0 \u00b5s")  # the load-1.0 rows
        self.assertEqual(st[5][0], "80% to 8%")


class MemoryTests(unittest.TestCase):
    def rows(self, kv, fmts):
        return [{"kv_heads": kv, "method": "cache " + f, "r2_vol": 0.7, "r2_gap": 0.8, "params": 1,
                 "tool_line": f"{f}: 10 steps in 1 s (1 us per step), cache {b} bytes per instrument"} for f, b in fmts]

    def test_bytes_come_from_the_engine_report_and_one_head_int8_is_shown_once(self):
        data = {"rows": [{"kv_heads": 4, "method": "pytorch fp32", "r2_vol": 0.7, "r2_gap": 0.8, "tool_line": "", "params": 1}]
                + self.rows(4, [("fp32", 65536), ("int8head", 24576), ("int8token", 18432)])
                + self.rows(1, [("fp32", 16384), ("int8head", 6144), ("int8token", 6144)])}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "g.json")
            write(p, json.dumps(data))
            out = bd.read_memory(p)
        self.assertEqual([r["bytes"] for r in out], [65536, 24576, 18432, 16384, 6144])
        self.assertEqual(out[-1]["label"], "1 shared key/value head, int8")

    def test_a_report_without_a_byte_count_is_refused(self):
        data = {"rows": [{"kv_heads": 4, "method": "cache fp32", "r2_vol": 0.7, "r2_gap": 0.8, "params": 1, "tool_line": "nothing here"}]}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "g.json")
            write(p, json.dumps(data))
            with self.assertRaises(ValueError):
                bd.read_memory(p)


class PageTests(unittest.TestCase):
    def test_the_real_results_build_a_page_with_the_data_inside(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "page.html")
            data = bd.build(os.path.join(HERE, "..", "metrics_stream.jsonl"), out)
            with open(out, encoding="utf-8") as f:
                html = f.read()
        self.assertNotIn("/*DATA*/null", html)
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertNotIn("http://", html.replace("http://www.w3.org", ""))  # nothing is fetched from the network
        self.assertEqual(len(data["stats"]), 6)
        self.assertEqual(len(data["memory"]), 8)
        self.assertEqual(len(data["burst"]), 8)
        self.assertEqual(len(data["cliff"]), 240)
        self.assertEqual(data["stats"][0][0], "6,144 B")  # the smallest measured cache

    def test_a_broken_metrics_stream_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.jsonl")
            write(p, '{"worker":0}\nnot json\n')
            with self.assertRaises(ValueError):
                bd.read_metrics(p)

    def test_the_closing_script_tag_cannot_be_forged_by_data(self):
        with tempfile.TemporaryDirectory() as d:
            m = os.path.join(d, "m.jsonl")
            write(m, '{"run":"</script><b>","worker":0}\n')
            out = os.path.join(d, "p.html")
            bd.build(m, out)
            with open(out, encoding="utf-8") as f:
                html = f.read()
        self.assertEqual(html.count("</script>"), 1)


class MetricsFileTests(unittest.TestCase):
    def test_the_recorded_stream_has_every_field_for_every_line(self):
        want = {"run", "worker", "t_ms", "queue", "handled", "processed", "dropped", "window", "step_p50", "step_p99", "step_max",
                "e2e_p50", "e2e_p99", "e2e_max", "lost"}
        with open(os.path.join(HERE, "..", "metrics_stream.jsonl"), encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        self.assertTrue(lines)
        for m in lines:
            self.assertEqual(set(m), want)
            self.assertTrue(m["step_p50"] <= m["step_p99"] <= m["step_max"])


if __name__ == "__main__":
    unittest.main()
