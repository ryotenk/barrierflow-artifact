import unittest
import numpy as np

from barrierflow.experiments.linear_attention import build_linear_attention_graph, run_linear_attention_experiment
from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
from barrierflow.experiments.run_baselines import run_linear_attention_comparison, run_synthetic_comparison
from barrierflow.models.op_templates import make_matmul
from barrierflow.models.resource_model import TARGETS
from barrierflow.verify.golden import generate_inputs, execute_graph
from barrierflow.analysis.critical_path import compute_asap


class TestP4Integration(unittest.TestCase):
    
    def test_run_linear_attention_comparison(self):
        # Quick integration test
        results = run_linear_attention_comparison(N=32, Df=16, Dv=16)
        self.assertIn("barrierflow", results)
        self.assertTrue(results["barrierflow"].makespan > 0)
        
    def test_run_synthetic_comparison(self):
        # Quick integration test
        results = run_synthetic_comparison(num_branches=2, work=128, shared_size=128)
        self.assertIn("barrierflow", results)
        self.assertTrue(results["barrierflow"].makespan > 0)
        
    def test_real_op_access_and_consistency(self):
        # Test GEMM generic boundary and phases
        # M=10, N=10, K=10, lanes=4
        gemm = make_matmul("gemm", "A", "B", "C", M=10, N=10, K=10, bits=32, lane_options=[4])
        cfg = gemm.configs[0]
        
        # Check that RateModel phases align with AccessPattern phases
        # Read A
        a_rate = cfg.read_rate_for("A")
        a_acc = cfg.read_access["A"]
        
        # Should be active at phase 0
        self.assertEqual(a_acc.phase_start, 0)
        # Should match rate boundary
        self.assertTrue(a_rate.at(0) > 0)
        
        # Test generic boundary: M=10, tile=4 -> 3 tiles (4, 4, 2)
        addrs = a_acc.addresses_at(0, lanes=4)
        self.assertTrue(len(addrs) > 0)
        
    def test_linear_attention_functional(self):
        g = build_linear_attention_graph(N=16, Df=16, Dv=16)
        
        # Schedule ASAP for functional sim
        asap = compute_asap(g)
        for op, t in asap.items():
            g.set_schedule(op, 0, t)
            
        inputs = generate_inputs(g, seed=42)
        outputs = execute_graph(g, inputs)
        
        self.assertIn("out", outputs)
        self.assertEqual(outputs["out"].shape, (16, 16))
        
    def test_synthetic_fork_join_functional(self):
        g = build_synthetic_fork_join(num_branches=3, work_per_branch=64, shared_tensor_size=64)
        
        # Schedule ASAP for functional sim
        asap = compute_asap(g)
        for op, t in asap.items():
            g.set_schedule(op, 0, t)
            
        inputs = generate_inputs(g, seed=42)
        outputs = execute_graph(g, inputs)
        
        self.assertIn("out", outputs)
        self.assertEqual(outputs["out"].shape, (64,))

if __name__ == '__main__':
    unittest.main()
