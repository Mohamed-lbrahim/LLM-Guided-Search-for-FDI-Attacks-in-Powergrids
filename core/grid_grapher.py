import pandapower as pp
import pandapower.networks as pn
import pandapower.topology as pt
import networkx as nx
from networkx.algorithms.community import louvain_communities
from typing import List

class Zone:
    """Represents a localized cluster of buses and their connections."""
    def __init__(self, zone_id: int):
        self.zone_id = zone_id
        self.buses = set()
        self.internal_lines = set()
        self.boundary_lines = set()

    def summary(self, net) -> str:
        sorted_buses = sorted(list(self.buses))
        n_zone = len(sorted_buses)
        slack_bus = net.ext_grid.bus.values[0]
        n_angles = sum(1 for b in sorted_buses if b != slack_bus)
        n_voltages = n_zone
        state_size = n_angles + n_voltages

        lines = [f"=== ZONE {self.zone_id} SUMMARY ==="]
        lines.append(f"Contains {n_zone} buses, {len(self.internal_lines)} internal lines, "
                     f"{len(self.boundary_lines)} boundary connections.")
        lines.append(f"\nSTATE VECTOR (size {state_size}):")
        lines.append(f"  x[0..{n_angles-1}] = voltage ANGLES for {n_angles} buses (radians)")
        lines.append(f"  x[{n_angles}..{state_size-1}] = voltage MAGNITUDES for {n_voltages} buses (pu)")
        lines.append(f"\nBUSES:")
        for b in sorted_buses:
            v = net.res_bus.at[b, "vm_pu"]
            p = net.res_bus.at[b, "p_mw"]
            load_info = ""
            if b in net.load.bus.values:
                load_info = f", load={net.load[net.load.bus == b].p_mw.sum():.1f}MW"
            gen_info = ""
            if b in net.gen.bus.values:
                gen_info = " [GEN]"
            if b in net.ext_grid.bus.values:
                gen_info = " [SLACK]"
            lines.append(f"  Bus {b+1}: V={v:.3f}pu, P={p:.1f}MW{load_info}{gen_info}")
        return "\n".join(lines)


def decompose_grid(net) -> List[Zone]:
    """
    Decompose a pandapower grid into optimal RAG Prompt Zones
    using Louvain Community Detection.
    """
    mg = pt.create_nxgraph(net)
    G = nx.Graph(mg)
    
    communities = list(louvain_communities(G, seed=42))
    
    zones = []
    for i, comm_buses in enumerate(communities):
        z = Zone(i + 1)
        z.buses = set(comm_buses)
        
        for line_idx, line in net.line.iterrows():
            from_in = line.from_bus in z.buses
            to_in = line.to_bus in z.buses
            if from_in and to_in:
                z.internal_lines.add(line_idx)
            elif from_in or to_in:
                z.boundary_lines.add(line_idx)
                
        for trafo_idx, trafo in net.trafo.iterrows():
            hv_in = trafo.hv_bus in z.buses
            lv_in = trafo.lv_bus in z.buses
            if hv_in and lv_in:
                z.internal_lines.add(f"trafo_{trafo_idx}")
            elif hv_in or lv_in:
                z.boundary_lines.add(f"trafo_{trafo_idx}")

        zones.append(z)
        
    return zones

if __name__ == "__main__":
    net = pn.case118()
    pp.runpp(net)
    
    zones = decompose_grid(net)
    print(f"Discovered {len(zones)} Zones.")
    for z in zones:
        print(f"Zone {z.zone_id}: {len(z.buses)} buses, {len(z.internal_lines)} lines, {len(z.boundary_lines)} boundary connections.")

