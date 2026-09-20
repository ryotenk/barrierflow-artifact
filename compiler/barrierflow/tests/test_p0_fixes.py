import unittest
import math

from barrierflow.ir.tensor import Tensor
from barrierflow.models.memory_library import tile_cost, best_bram_geometry
from barrierflow.solver.memory_planner import ConflictCertificate
from barrierflow.analysis.liveness import compute_lifetimes, lifetimes_overlap

class DummyTensor:
    def __init__(self, name, word_width, depth, is_output=False):
        self.name = name
        self.word_width = word_width
        self.depth = depth
        self.is_output = is_output
        self.producer = None
        self.consumers = []
        self.bits = word_width
        self.num_elements = depth

class DummyEntry:
    def __init__(self, start, finish):
        self.start = start
        self.finish = finish

class DummyGraph:
    def __init__(self):
        self.tensors = {}
        self.schedule = True
        
    def get_schedule_entry(self, op_name):
        return DummyEntry(0, 10)
        
    def get_operation(self, op_name):
        class DummyOp:
            config = None
        return DummyOp()

class TestP0Fixes(unittest.TestCase):
    
    def test_bram_capacity_mode(self):
        # TDP should max at 36 wide
        w, d = best_bram_geometry(64, 'bram_tdp')
        self.assertEqual(w, 36)
        self.assertEqual(d, 1024)
        
        # SDP should allow 72 wide
        w, d = best_bram_geometry(64, 'bram_sdp')
        self.assertEqual(w, 72)
        self.assertEqual(d, 512)

    def test_bank_partitioning_cost(self):
        # Tensor 8192 depth x 32 bits
        # B=1 -> 8192 depth -> 8192/1024 = 8 tiles
        cost_b1 = tile_cost(32, 8192, banks=1, replicas=1, mode='bram_tdp')
        self.assertEqual(cost_b1, 8)
        
        # B=2 -> 4096 depth per bank -> 4096/1024 = 4 tiles per bank
        # Total tiles = 4 * 2 = 8 tiles (cost doesn't multiply by B)
        cost_b2 = tile_cost(32, 8192, banks=2, replicas=1, mode='bram_tdp')
        self.assertEqual(cost_b2, 8)

        # B=4 -> 2048 depth per bank -> 2 tiles per bank
        # Total tiles = 2 * 4 = 8 tiles
        cost_b4 = tile_cost(32, 8192, banks=4, replicas=1, mode='bram_tdp')
        self.assertEqual(cost_b4, 8)

    def test_output_lifetime(self):
        graph = DummyGraph()
        t1 = DummyTensor("out_tensor", 32, 1024, is_output=True)
        t2 = DummyTensor("temp_tensor", 32, 1024, is_output=False)
        t2.producer = "some_op" # This will give it start_time=10, end_time=10 (since get_schedule_entry returns finish=10)
        t1.producer = "some_op" # out_tensor also starts at 10, ends at inf
        
        # Let's add a consumer to temp_tensor so it lives from 10 to 20
        # Actually dummy graph get_schedule_entry returns finish=10 and start=0, so end_time = max(10, 10)=10
        # So temp_tensor lifetime = [10, 10). overlap requires strictly greater than 0.
        # Let's mock end_time by just checking the returned lifetimes instead of overlap.
        
        graph.tensors = {"out_tensor": t1, "temp_tensor": t2}
        
        lifetimes = compute_lifetimes(graph)
        # out_tensor should have infinite lifetime end
        self.assertEqual(lifetimes["out_tensor"][1], float('inf'))
        self.assertEqual(lifetimes["temp_tensor"][1], 10)

if __name__ == '__main__':
    unittest.main()
