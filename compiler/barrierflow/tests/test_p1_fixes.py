import unittest

from barrierflow.ir.access import RateModel
from barrierflow.models.op_templates import make_matmul
from barrierflow.solver.alias_allocator import allocate_aliases, AliasAllocation
from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.analysis.port_pressure import compute_peak_demand

class DummyTensor:
    def __init__(self, name, depth):
        self.name = name
        self.depth = depth
        self.num_elements = depth
        self.producer = None
        self.consumers = []
        self.is_output = False

class DummyEntry:
    def __init__(self, op_name, start, finish):
        self.op_name = op_name
        self.start = start
        self.finish = finish

class DummyGraph:
    def __init__(self):
        self.tensors = {}
        self.operations = {}
        self.schedule = {}
        
    def get_tensor(self, t_name):
        return self.tensors[t_name]
        
    def get_operation(self, op_name):
        return self.operations[op_name]
        
    def get_schedule_entry(self, op_name):
        return self.schedule[op_name]

class TestP1Fixes(unittest.TestCase):
    
    def test_phased_rate_model(self):
        # A phased rate model with LOAD (0-10), COMPUTE (10-100), DRAIN (100-110)
        rm = RateModel.phased([
            (0, 10, 16.0),
            (10, 100, 2.0),
            (100, 110, 8.0)
        ])
        
        self.assertEqual(rm.at(5), 16.0)
        self.assertEqual(rm.at(50), 2.0)
        self.assertEqual(rm.at(105), 8.0)
        self.assertEqual(rm.at(120), 0.0)
        self.assertEqual(rm.peak(120), 16.0)
        
    def test_make_matmul_phases(self):
        op = make_matmul("gemm1", "A", "B", "C", M=16, N=16, K=16, lane_options=[16])
        config = op.configs[0]
        # Lanes = 16
        # LOAD = M*K/lanes = 16*16/16 = 16
        # COMPUTE = M*N*K/lanes = 16*16*16/16 = 256
        # DRAIN = M*N/lanes = 16*16/16 = 16
        
        rm_a = config.read_rate["A"]
        self.assertEqual(rm_a.at(0), 16.0)
        self.assertEqual(rm_a.at(15), 16.0)
        self.assertEqual(rm_a.at(16), 0.0)
        
        rm_b = config.read_rate["B"]
        self.assertEqual(rm_b.at(0), 0.0)
        self.assertEqual(rm_b.at(16), 16.0)
        self.assertEqual(rm_b.at(31), 16.0)
        self.assertEqual(rm_b.at(32), 0.0)
        
        rm_c = config.write_rate["C"]
        self.assertEqual(rm_c.at(287), 0.0)
        self.assertEqual(rm_c.at(288), 16.0)
        self.assertEqual(rm_c.at(303), 16.0)
        
    def test_2d_rectangle_packing(self):
        graph = DummyGraph()
        graph.tensors = {
            "T1": DummyTensor("T1", 1000),
            "T2": DummyTensor("T2", 500),
            "T3": DummyTensor("T3", 500),
        }
        
        # We need to mock lifetimes
        import barrierflow.analysis.liveness
        original_lifetimes = barrierflow.analysis.liveness.compute_lifetimes
        
        # T1 lives from 0 to 10
        # T2 lives from 5 to 15 (overlaps with T1)
        # T3 lives from 15 to 25 (does not overlap with T2 or T1)
        
        def mock_compute_lifetimes(g):
            return {
                "T1": (0, 10),
                "T2": (5, 15),
                "T3": (15, 25)
            }
            
        barrierflow.analysis.liveness.compute_lifetimes = mock_compute_lifetimes
        
        try:
            allocs = allocate_aliases(graph, ["T1", "T2", "T3"], 4096)
            
            addr_map = {a.tensor_name: a.base_address for a in allocs}
            
            # T1 is largest (1000), goes first at 0
            self.assertEqual(addr_map["T1"], 0)
            
            # T2 overlaps with T1, so it must be placed above T1 (at 1000)
            self.assertEqual(addr_map["T2"], 1000)
            
            # T3 (500) does NOT overlap with T1 or T2, it can be placed at 0!
            self.assertEqual(addr_map["T3"], 0)
            
        finally:
            barrierflow.analysis.liveness.compute_lifetimes = original_lifetimes

if __name__ == '__main__':
    unittest.main()
