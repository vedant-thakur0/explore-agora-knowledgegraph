"""Visualization of causal graph and query results.

Renders the causal paths behind a query result as an interactive PyVis HTML graph, and
exports the same paths as JSON for d3.js. Logic preserved from the monolith's
``GraphVisualizer``.
"""

from __future__ import annotations

import json
from typing import List

import networkx as nx
from pyvis.network import Network

from .schema import CausalPath, QueryResult


class GraphVisualizer:
    """Visualize causal graph and query results"""

    def __init__(self, graph: nx.MultiDiGraph):
        self.graph = graph
        self.node_colors = {
            'Document': '#3498db',
            'Section': '#9b59b6',
            'Segment': '#2ecc71',
            'Actor': '#e74c3c',
            'Action': '#f39c12',
            'Object': '#1abc9c',
            'RiskFactor': '#e67e22',
            'Strategy': '#16a085',
            'ApplicationDomain': '#8e44ad',
            'Enforcement': '#c0392b',
            'Theme': '#6c3483',
            'Authority': '#1f618d',
        }

    def visualize_query_result(self,
                               result: QueryResult,
                               paths: List[CausalPath],
                               output_file: str = 'query_result.html'):
        """Visualize the causal paths used in query result"""

        net = Network(height='750px', width='100%', directed=True, notebook=False)
        net.barnes_hut()

        all_nodes = set()
        all_edges = set()

        for path in paths:
            for node in path.nodes:
                all_nodes.add(node.id)

            for edge in path.edges:
                all_edges.add((edge.source_id, edge.target_id, edge.type.value))

        for node_id in all_nodes:
            if self.graph.has_node(node_id):
                node_data = self.graph.nodes[node_id]
                node_type = node_data['type']
                props = node_data.get('properties', {})

                label = str(props.get('name', node_id))
                if len(label) > 50:
                    label = label[:47] + '...'

                title = f"Type: {node_type}\n"
                title += f"Confidence: {node_data.get('confidence', 0):.2f}\n"
                for k, v in props.items():
                    if isinstance(v, str) and len(v) < 100:
                        title += f"{k}: {v}\n"

                net.add_node(
                    node_id,
                    label=label,
                    title=title,
                    color=self.node_colors.get(node_type, '#95a5a6'),
                    size=25
                )

        for source_id, target_id, edge_type in all_edges:
            if self.graph.has_node(source_id) and self.graph.has_node(target_id):
                edge_data_list = self.graph.get_edge_data(source_id, target_id)
                if edge_data_list:
                    edge_key = list(edge_data_list.keys())[0]
                    edge_data = edge_data_list[edge_key]

                    net.add_edge(
                        source_id,
                        target_id,
                        label=edge_type,
                        title=f"Confidence: {edge_data.get('confidence', 0):.2f}",
                        arrows='to',
                        color={'color': '#7f8c8d', 'highlight': '#2c3e50'}
                    )

        net.save_graph(output_file)
        print(f"Visualization saved to {output_file}")

        return output_file

    def export_for_d3(self, paths: List[CausalPath], output_file: str = 'graph_data.json'):
        """Export graph data for d3.js visualization"""

        nodes = []
        links = []
        node_set = set()

        for path in paths:
            for node in path.nodes:
                if node.id not in node_set:
                    nodes.append({
                        'id': node.id,
                        'type': node.type.value,
                        'label': node.properties.get('name', node.id),
                        'confidence': node.confidence
                    })
                    node_set.add(node.id)

            for edge in path.edges:
                links.append({
                    'source': edge.source_id,
                    'target': edge.target_id,
                    'type': edge.type.value,
                    'confidence': edge.confidence
                })

        graph_data = {
            'nodes': nodes,
            'links': links
        }

        with open(output_file, 'w') as f:
            json.dump(graph_data, f, indent=2)

        print(f"D3 data exported to {output_file}")

        return output_file
