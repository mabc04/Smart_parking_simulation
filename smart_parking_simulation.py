"""
Smart Parking Allocation System
Modeling and Simulation Case Study
"""

import random
import math
import statistics
from dataclasses import dataclass, field
from typing import Optional
from collections import deque


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class ParkingSlot:
    slot_id: int
    row: int
    col: int
    is_occupied: bool = False
    vehicle_id: Optional[int] = None
    occupied_at: float = 0.0

    def distance_from_entrance(self) -> float:
        """Manhattan distance from entrance (0, 0)."""
        return abs(self.row) + abs(self.col)


@dataclass
class Vehicle:
    vehicle_id: int
    arrival_time: float
    parking_duration: float          # how long they plan to stay
    assigned_slot: Optional[int] = None
    parked_at: float = 0.0
    search_time: float = 0.0
    wait_time: float = 0.0
    did_park: bool = False


@dataclass
class SimulationMetrics:
    total_vehicles: int = 0
    parked_vehicles: int = 0
    turned_away: int = 0
    search_times: list = field(default_factory=list)
    wait_times: list = field(default_factory=list)
    utilization_snapshots: list = field(default_factory=list)


# ─────────────────────────────────────────────
# PARKING LOT
# ─────────────────────────────────────────────

class ParkingLot:
    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.slots: list[ParkingSlot] = []
        self._build_lot()

    def _build_lot(self):
        slot_id = 0
        for r in range(self.rows):
            for c in range(self.cols):
                self.slots.append(ParkingSlot(slot_id, r, c))
                slot_id += 1

    @property
    def total_slots(self) -> int:
        return len(self.slots)

    @property
    def occupied_count(self) -> int:
        return sum(1 for s in self.slots if s.is_occupied)

    @property
    def available_count(self) -> int:
        return self.total_slots - self.occupied_count

    @property
    def utilization_rate(self) -> float:
        return self.occupied_count / self.total_slots if self.total_slots > 0 else 0.0

    def find_nearest_slot(self) -> Optional[ParkingSlot]:
        """Return the nearest available slot to the entrance."""
        available = [s for s in self.slots if not s.is_occupied]
        if not available:
            return None
        return min(available, key=lambda s: s.distance_from_entrance())

    def find_random_slot(self) -> Optional[ParkingSlot]:
        """Traditional: driver picks a random available slot."""
        available = [s for s in self.slots if not s.is_occupied]
        if not available:
            return None
        return random.choice(available)

    def assign_slot(self, slot: ParkingSlot, vehicle: Vehicle, current_time: float):
        slot.is_occupied = True
        slot.vehicle_id = vehicle.vehicle_id
        slot.occupied_at = current_time
        vehicle.assigned_slot = slot.slot_id
        vehicle.parked_at = current_time
        vehicle.search_time = slot.distance_from_entrance() * 0.5   # 0.5 min per unit
        vehicle.did_park = True

    def release_slot(self, slot_id: int):
        self.slots[slot_id].is_occupied = False
        self.slots[slot_id].vehicle_id = None


# ─────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────

class SmartParkingSimulation:
    """
    Discrete-event simulation of a parking lot.

    Parameters
    ----------
    total_slots      : number of parking slots
    sim_duration     : total simulation time in minutes
    arrival_rate     : average vehicles per minute (Poisson)
    min_park_time    : minimum parking duration (minutes)
    max_park_time    : maximum parking duration (minutes)
    strategy         : 'smart' (nearest-slot) or 'traditional' (random)
    seed             : random seed for reproducibility
    """

    def __init__(
        self,
        total_slots: int = 50,
        sim_duration: float = 480,      # 8-hour day
        arrival_rate: float = 0.3,      # vehicles/min
        min_park_time: float = 15,
        max_park_time: float = 120,
        strategy: str = "smart",
        seed: int = 42,
    ):
        self.sim_duration = sim_duration
        self.arrival_rate = arrival_rate
        self.min_park_time = min_park_time
        self.max_park_time = max_park_time
        self.strategy = strategy
        random.seed(seed)

        # Build a square-ish lot
        cols = math.ceil(math.sqrt(total_slots))
        rows = math.ceil(total_slots / cols)
        self.lot = ParkingLot(rows, cols)

        self.metrics = SimulationMetrics()
        self.vehicles: list[Vehicle] = []
        self._event_queue: list[tuple[float, str, int]] = []   # (time, type, id)
        self._vehicle_counter = 0

    # ── event helpers ──────────────────────────────────────────

    def _schedule(self, time: float, etype: str, vid: int):
        self._event_queue.append((time, etype, vid))
        self._event_queue.sort(key=lambda e: e[0])

    def _next_arrival_time(self, current: float) -> float:
        """Exponential inter-arrival time (Poisson process)."""
        return current + random.expovariate(self.arrival_rate)

    def _parking_duration(self) -> float:
        return random.uniform(self.min_park_time, self.max_park_time)

    # ── main simulation loop ───────────────────────────────────

    def run(self) -> SimulationMetrics:
        print(f"\n{'='*60}")
        print(f"  Strategy : {self.strategy.upper()}")
        print(f"  Slots    : {self.lot.total_slots}  |  Duration: {self.sim_duration} min")
        print(f"  Arrival  : {self.arrival_rate} vehicles/min")
        print(f"{'='*60}")

        # Schedule first arrival
        self._schedule(self._next_arrival_time(0), "arrival", -1)

        current_time = 0.0
        snapshot_interval = 30        # record utilization every 30 min

        while self._event_queue:
            time, etype, vid = self._event_queue.pop(0)

            if time > self.sim_duration:
                break

            current_time = time

            # ── utilization snapshot ──
            if not self.metrics.utilization_snapshots or \
               current_time - self.metrics.utilization_snapshots[-1][0] >= snapshot_interval:
                self.metrics.utilization_snapshots.append(
                    (current_time, self.lot.utilization_rate)
                )

            if etype == "arrival":
                self._handle_arrival(current_time)
                # schedule next arrival
                next_t = self._next_arrival_time(current_time)
                if next_t <= self.sim_duration:
                    self._schedule(next_t, "arrival", -1)

            elif etype == "departure":
                self._handle_departure(vid, current_time)

        self._print_results()
        return self.metrics

    def _handle_arrival(self, current_time: float):
        self._vehicle_counter += 1
        duration = self._parking_duration()
        vehicle = Vehicle(
            vehicle_id=self._vehicle_counter,
            arrival_time=current_time,
            parking_duration=duration,
        )
        self.vehicles.append(vehicle)
        self.metrics.total_vehicles += 1

        # pick a slot according to strategy
        if self.strategy == "smart":
            slot = self.lot.find_nearest_slot()
        else:
            slot = self.lot.find_random_slot()

        if slot is None:
            # lot is full – vehicle turned away
            self.metrics.turned_away += 1
            vehicle.wait_time = 0
        else:
            self.lot.assign_slot(slot, vehicle, current_time)
            self.metrics.parked_vehicles += 1
            self.metrics.search_times.append(vehicle.search_time)
            # schedule departure
            self._schedule(
                current_time + duration, "departure", vehicle.vehicle_id
            )

    def _handle_departure(self, vehicle_id: int, current_time: float):
        vehicle = next((v for v in self.vehicles if v.vehicle_id == vehicle_id), None)
        if vehicle and vehicle.assigned_slot is not None:
            self.lot.release_slot(vehicle.assigned_slot)

    # ── results ───────────────────────────────────────────────

    def _print_results(self):
        m = self.metrics
        avg_search = statistics.mean(m.search_times) if m.search_times else 0
        avg_util = (
            statistics.mean([u for _, u in m.utilization_snapshots])
            if m.utilization_snapshots else 0
        )
        park_rate = m.parked_vehicles / m.total_vehicles * 100 if m.total_vehicles else 0

        print(f"\n{'─'*60}")
        print(f"  Total vehicles arrived  : {m.total_vehicles}")
        print(f"  Successfully parked     : {m.parked_vehicles}  ({park_rate:.1f}%)")
        print(f"  Turned away (lot full)  : {m.turned_away}")
        print(f"  Avg search time         : {avg_search:.2f} min")
        print(f"  Avg slot utilization    : {avg_util*100:.1f}%")
        print(f"{'─'*60}")


# ─────────────────────────────────────────────
# COMPARISON RUNNER
# ─────────────────────────────────────────────

def run_comparison(
    total_slots: int = 50,
    sim_duration: float = 480,
    arrival_rate: float = 0.3,
    seed: int = 42,
):
    print("\n" + "=" * 60)
    print("  SMART PARKING ALLOCATION SYSTEM — SIMULATION")
    print("=" * 60)

    smart = SmartParkingSimulation(
        total_slots=total_slots,
        sim_duration=sim_duration,
        arrival_rate=arrival_rate,
        strategy="smart",
        seed=seed,
    )
    m_smart = smart.run()

    trad = SmartParkingSimulation(
        total_slots=total_slots,
        sim_duration=sim_duration,
        arrival_rate=arrival_rate,
        strategy="traditional",
        seed=seed,
    )
    m_trad = trad.run()

    # ── side-by-side comparison ──
    print("\n" + "=" * 60)
    print("  COMPARISON: Smart vs Traditional")
    print("=" * 60)
    headers = ["Metric", "Smart (Nearest)", "Traditional (Random)"]
    rows = [
        ["Total Vehicles", m_smart.total_vehicles, m_trad.total_vehicles],
        ["Parked", m_smart.parked_vehicles, m_trad.parked_vehicles],
        ["Turned Away", m_smart.turned_away, m_trad.turned_away],
        [
            "Avg Search Time (min)",
            f"{statistics.mean(m_smart.search_times):.2f}" if m_smart.search_times else "N/A",
            f"{statistics.mean(m_trad.search_times):.2f}" if m_trad.search_times else "N/A",
        ],
        [
            "Avg Utilization %",
            f"{statistics.mean([u for _, u in m_smart.utilization_snapshots])*100:.1f}" if m_smart.utilization_snapshots else "N/A",
            f"{statistics.mean([u for _, u in m_trad.utilization_snapshots])*100:.1f}" if m_trad.utilization_snapshots else "N/A",
        ],
    ]

    col_w = [24, 18, 22]
    sep = "─" * (sum(col_w) + 6)
    print(sep)
    print(f"  {headers[0]:<{col_w[0]}} {headers[1]:<{col_w[1]}} {headers[2]:<{col_w[2]}}")
    print(sep)
    for r in rows:
        print(f"  {str(r[0]):<{col_w[0]}} {str(r[1]):<{col_w[1]}} {str(r[2]):<{col_w[2]}}")
    print(sep)

    # ── improvement summary ──
    if m_smart.search_times and m_trad.search_times:
        s_avg = statistics.mean(m_smart.search_times)
        t_avg = statistics.mean(m_trad.search_times)
        if t_avg > 0:
            improvement = (t_avg - s_avg) / t_avg * 100
            print(f"\n  Search time improvement: {improvement:.1f}% faster with Smart Allocation")

    print()


# ─────────────────────────────────────────────
# SCENARIO TESTING
# ─────────────────────────────────────────────

def run_scenarios():
    """Test system under different traffic loads."""
    print("\n" + "=" * 60)
    print("  SCENARIO TESTING (varying arrival rates)")
    print("=" * 60)

    scenarios = [
        ("Low traffic",    0.15),
        ("Normal traffic", 0.30),
        ("Peak traffic",   0.50),
    ]

    for name, rate in scenarios:
        print(f"\n  ▶ {name}  (arrival rate = {rate} vehicles/min)")
        sim = SmartParkingSimulation(
            total_slots=50,
            sim_duration=480,
            arrival_rate=rate,
            strategy="smart",
            seed=42,
        )
        sim.run()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Run full comparison (smart vs traditional)
    run_comparison(
        total_slots=50,       # 50 parking slots
        sim_duration=480,     # 8-hour simulation
        arrival_rate=0.3,     # ~18 vehicles/hour
        seed=42,
    )

    # 2. Scenario testing under different loads
    run_scenarios()
