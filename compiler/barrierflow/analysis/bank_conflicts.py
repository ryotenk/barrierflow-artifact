from __future__ import annotations

from typing import Optional
from barrierflow.ir.access import AccessPattern

def evaluate_bank_function(addresses: list[int], num_banks: int) -> dict[int, int]:
    """
    Evaluate bank accesses for a set of addresses.
    Returns map of bank -> access count.
    """
    bank_counts = {}
    for addr in addresses:
        bank = addr % num_banks
        bank_counts[bank] = bank_counts.get(bank, 0) + 1
    return bank_counts

def check_concurrent_set_conflicts(bank_counts: dict[int, int], ports_per_bank: int) -> bool:
    """
    Check if any bank exceeds ports_per_bank.
    """
    return any(count > ports_per_bank for count in bank_counts.values())

def is_conflict_free(access: AccessPattern, num_banks: int, lanes: int, ports_per_bank: int = 2) -> bool:
    """
    Check conflict-freedom for banking (eq 37).
    For each cycle's concurrent access set, check that no bank receives more than ports_per_bank accesses.
    """
    if hasattr(access, 'relevant_cycles'):
        cycles = access.relevant_cycles(lanes)
    else:
        period = getattr(access, 'period', 256) 
        cycles = range(period)
        
    for cycle in cycles:
        addrs = access.addresses_at(cycle, lanes)
        counts = evaluate_bank_function(addrs, num_banks)
        if check_concurrent_set_conflicts(counts, ports_per_bank):
            return False
    return True

def find_min_conflict_free_banks(access: AccessPattern, lanes: int, ports_per_bank: int = 2) -> Optional[int]:
    """
    Find smallest power-of-2 B_t that is conflict-free.
    """
    for power in range(1, 10):  # Try powers of 2 up to 512 banks
        num_banks = 2 ** power
        if is_conflict_free(access, num_banks, lanes, ports_per_bank):
            return num_banks
    return None
