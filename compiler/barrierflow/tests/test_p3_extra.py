import unittest

from barrierflow.models.memory_library import MemoryPlan, tile_cost, ReplicationPolicy
from barrierflow.analysis.port_pressure import compute_pool_demand
from barrierflow.ir.graph import BarrierFlowGraph
from barrierflow.ir.tensor import Tensor
from barrierflow.solver.alias_allocator import allocate_aliases
import barrierflow.analysis.liveness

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

class TestP3Extra(unittest.TestCase):
    
    def test_replication_model(self):
        # BRAM TDP has 2 ports per bank; 4 banks x 2 replicas => 16 read slots.
        mirror = MemoryPlan(memory_class='bram_tdp', banks=4, replicas=2, pool_policy='mirror',
                            replication_policy=ReplicationPolicy.READ_ONLY, read_latency=1,
                            bram=0, lutram_words=0, lut=0)
        self.assertEqual(mirror.read_capacity, 16)
        # A READ_ONLY mirror has no coherence mechanism, so it accepts no writes.
        self.assertEqual(mirror.write_capacity, 0)
        self.assertFalse(mirror.accepts_writes)
        self.assertFalse(mirror.bank_service_ok(reads=0, writes=1))

        # BROADCAST_ON_WRITE replicates each write into every replica, so write
        # bandwidth stays banks x ports = 8 while reads still scale with R.
        bcast = MemoryPlan(memory_class='bram_tdp', banks=4, replicas=2, pool_policy='mirror',
                           replication_policy=ReplicationPolicy.BROADCAST_ON_WRITE, read_latency=1,
                           bram=0, lutram_words=0, lut=0)
        self.assertEqual(bcast.read_capacity, 16)
        self.assertEqual(bcast.write_capacity, 8)
        self.assertTrue(bcast.accepts_writes)
        # Per bank: reads + R*writes <= R*ports  =>  with R=2, ports=2:
        self.assertTrue(bcast.bank_service_ok(reads=4, writes=0))   # 4 <= 4
        self.assertTrue(bcast.bank_service_ok(reads=2, writes=1))   # 2 + 2 <= 4
        self.assertFalse(bcast.bank_service_ok(reads=3, writes=1))  # 3 + 2 > 4
        self.assertFalse(bcast.bank_service_ok(reads=0, writes=3))  # 6 > 4

        # An unreplicated pool degenerates to reads + writes <= ports.
        plain = MemoryPlan(memory_class='bram_tdp', banks=1, replicas=1, pool_policy='packed',
                           replication_policy=None, read_latency=1, bram=0, lutram_words=0, lut=0)
        self.assertTrue(plain.bank_service_ok(reads=1, writes=1))
        self.assertFalse(plain.bank_service_ok(reads=2, writes=1))
        
    def test_banking_bram_cost(self):
        # word_width=32, mode='bram_tdp' uses 36Kb configs (36 width, 1024 depth)
        
        # Depth 8192, Banks 1
        # depth per bank = 8192
        # tiles per bank depth = ceil(8192/1024) = 8
        # total = 8 * 1 = 8
        cost1 = tile_cost(32, 8192, banks=1, replicas=1, mode='bram_tdp')
        self.assertEqual(cost1, 8)
        
        # Depth 8192, Banks 4
        # depth per bank = ceil(8192/4) = 2048
        # tiles per bank depth = ceil(2048/1024) = 2
        # total = 2 * 4 = 8
        cost4 = tile_cost(32, 8192, banks=4, replicas=1, mode='bram_tdp')
        self.assertEqual(cost4, 8)

    def test_run_synthetic_comparison(self):
        from barrierflow.experiments.run_baselines import run_synthetic_comparison
        results = run_synthetic_comparison(num_branches=2, work=1000, shared_size=1024)
        self.assertIn("barrierflow", results)
        
    def test_run_linear_attention_comparison(self):
        from barrierflow.experiments.run_baselines import run_linear_attention_comparison
        results = run_linear_attention_comparison(N=32, Df=16, Dv=16)
        self.assertIn("barrierflow", results)

if __name__ == '__main__':
    unittest.main()
