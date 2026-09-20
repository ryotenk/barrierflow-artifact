import unittest
import numpy as np

from barrierflow.verify.golden import golden_linear_attention, verify_schedule_equivalence
from barrierflow.analysis.bank_conflicts import is_conflict_free
from barrierflow.ir.access import AccessPattern
from barrierflow.models.resource_model import ResourceUsage, FPGATarget, check_budget, compute_resource_usage
from barrierflow.models.memory_library import MemoryPlan, ReplicationPolicy

class MockAccess(AccessPattern):
    def __init__(self, addrs):
        self.addrs = addrs
        self.period = len(addrs)
        
    def addresses_at(self, relative_cycle: int, lanes: int) -> list[int]:
        idx = relative_cycle % self.period
        return self.addrs[idx]
        
    def relevant_cycles(self, lanes: int) -> range:
        return range(self.period)

class TestP3Verifications(unittest.TestCase):
    
    def test_bank_conflicts(self):
        # 4 cycles, 4 lanes
        addrs = [
            [0, 1, 2, 3], # cycle 0
            [4, 5, 6, 7], # cycle 1
            [8, 9, 10, 11], # cycle 2
            [0, 4, 8, 12] # cycle 3 (stride 4)
        ]
        access = MockAccess(addrs)
        
        # With 4 banks, [0,4,8,12] all go to bank 0.
        # Max ports per bank is 2. So cycle 3 will cause a conflict.
        self.assertFalse(is_conflict_free(access, num_banks=4, lanes=4, ports_per_bank=2))
        
        # With 8 banks, [0,4,8,12] go to banks 0, 4, 0, 4. 
        # Bank 0 gets 2 accesses, Bank 4 gets 2 accesses. This is <= 2.
        self.assertTrue(is_conflict_free(access, num_banks=8, lanes=4, ports_per_bank=2))
        
    def test_resource_budgeting(self):
        target = FPGATarget('test', dsp_max=100, lut_max=1000, ff_max=1000, bram_max=50, lutram_max=50, clock_ns=10.0)
        
        usage = ResourceUsage(dsp=50, lut=500, ff=500, bram=25, lutram=0)
        ok, violations = check_budget(usage, target)
        self.assertTrue(ok)
        self.assertEqual(len(violations), 0)
        
        usage_bad = ResourceUsage(dsp=150, lut=500, ff=500, bram=25, lutram=0)
        ok, violations = check_budget(usage_bad, target)
        self.assertFalse(ok)
        self.assertEqual(len(violations), 1)
        self.assertIn("DSP", violations[0])
        
    def test_golden_linear_attention(self):
        Q = np.random.randint(-10, 10, size=(16, 16)).astype(np.int32)
        K = np.random.randint(-10, 10, size=(16, 16)).astype(np.int32)
        V = np.random.randint(-10, 10, size=(16, 16)).astype(np.int32)
        
        O = golden_linear_attention(Q, K, V, fixed_point=True)
        self.assertEqual(O.shape, (16, 16))
        self.assertEqual(O.dtype, np.int32)

if __name__ == '__main__':
    unittest.main()
