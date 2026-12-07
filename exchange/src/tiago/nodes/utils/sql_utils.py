import math
from pathlib import Path
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from typing import Optional, Any
from pydantic import BaseModel, Field
import plotly.graph_objects as go
from openai import OpenAI
from typing import Any, Optional
from pydantic import BaseModel, Field
import re


client =  OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # random str
        )


def check_spatial_relation(pos1, pos2, bbox1, bbox2, threshold_dist=2.0, outliers_dist=0.1):
    """
    Evaluates the geometric relationship between two objects.
    
    Args:
        pos1, pos2 (tuple): Centroid coordinates (x, y, z).
        bbox1, bbox2 (tuple): 3D bounding boxes (x_min, x_max, y_min, y_max, z_min, z_max).
        threshold_dist (float): Maximum allowed distance between centroids.
        outliers_dist (float): Tolerance for bounding box contact and overlap noise.
        
    Returns:
        str: 'in', 'on_top', 'alongside', 'near', or 'none'.
    """
    x1, y1, z1 = pos1
    x2, y2, z2 = pos2
    
    # 1. Early Exit: Distance Filter
    # Calculate Euclidean distance between the centroids
    dist = math.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)
    if dist > threshold_dist:
        return 'none'
        
    x_min1, x_max1, y_min1, y_max1, z_min1, z_max1 = bbox1
    x_min2, x_max2, y_min2, y_max2, z_min2, z_max2 = bbox2
    
    # 2. Containment Check ('in')
    # Using outliers_dist to allow a slight margin of error for noisy point clouds
    if (x_min1 >= x_min2 - outliers_dist and x_max1 <= x_max2 + outliers_dist and
        y_min1 >= y_min2 - outliers_dist and y_max1 <= y_max2 + outliers_dist and
        z_min1 >= z_min2 - outliers_dist and z_max1 <= z_max2 + outliers_dist):
        return 'in'
        
    if (x_min2 >= x_min1 - outliers_dist and x_max2 <= x_max1 + outliers_dist and
        y_min2 >= y_min1 - outliers_dist and y_max2 <= y_max1 + outliers_dist and
        z_min2 >= z_min1 - outliers_dist and z_max2 <= z_max1 + outliers_dist):
        return 'in'

    # Calculate overlaps (adding outliers_dist to relax the strict geometric boundaries)
    x_overlap = (min(x_max1, x_max2) - max(x_min1, x_min2)) + outliers_dist
    y_overlap = (min(y_max1, y_max2) - max(y_min1, y_min2)) + outliers_dist
    z_overlap = (min(z_max1, z_max2) - max(z_min1, z_min2)) + outliers_dist

    # 3. Vertical Stacking Check ('on_top')
    # Requires overlap on X and Y planes, and contact on the Z boundary
    if x_overlap > 0 and y_overlap > 0:
        if abs(z_min1 - z_max2) <= outliers_dist:
            return 'on_top'
        if abs(z_min2 - z_max1) <= outliers_dist:
            return 'on_top'

    # 4. Horizontal Proximity Check ('alongside')
    # Requires overlap on Z plane, and contact on either X or Y boundaries
    if z_overlap > 0:
        # Close on X-axis, overlapping on Y
        if y_overlap > 0 and (abs(x_min1 - x_max2) <= outliers_dist or abs(x_min2 - x_max1) <= outliers_dist):
            return 'alongside'
        # Close on Y-axis, overlapping on X
        if x_overlap > 0 and (abs(y_min1 - y_max2) <= outliers_dist or abs(y_min2 - y_max1) <= outliers_dist):
            return 'alongside'
            
    # 5. Generic Proximity Check ('near')
    # If the objects do not strictly touch or overlap, but are relatively close.
    # We use a fraction of the threshold_dist as a dynamic radius (e.g., 20% of max distance).
    if dist <= (threshold_dist * 0.2):
        return 'near'

    # 6. Default Fallback
    # Objects are within threshold_dist but don't meet any specific structural relation
    return 'none'


class SemanticResponse(BaseModel):
    """
    System report regarding semantic or geometric relationship.
    """
    comment: str = Field(
        description="very short comment, maximum one row about on why you used the 'relation' in relation field"
    )
    semantic: str = Field(
        description="Fundamental semantic concepts ['logical', 'semantic', 'none']."
    )
    
    model_config = {
        "extra": "forbid"
    }


def check_semantic_relation(label1: str, label2: str, spatial: str = 'none', model: str = "qwen2.5-coder:3b") -> tuple[str, Optional[str]]:
    """
    Validates the relationship by cleaning the LLM response and logging any errors.
    """
    prompt = rf"""
        Role: Mobile Robot Semantic Graph Evaluator.
        Task: Identify the spatial location and semantic relationship of Object 1 RELATIVE to Object 2 based on their 3D coordinates and scale.

        CRITICAL DEFINITIONS:
        [Semantic Allowed Values]
        - 'logical': Functional interaction (e.g., cup and coffee machine).
        - 'semantic': Same room/category context (e.g., chair and desk).
        - 'none': Completely independent.

        RULES:
        1. The "semantic" field MUST be strictly one of: ['logical', 'semantic', 'none'].
        2. If any label is too generic (like 'object', 'shape'), set semantic to 'none'.
        3. The "comment" MUST be a single line maximum explaining the semantic reason.

        INPUTS:
        - Object 1: {label1} 
        - Object 2: {label2} 

        OUTPUT FORMAT:
        Output ONLY a valid JSON object matching this exact format, with NO markdown formatting (do NOT use ```json), and NO conversational text:
        {{
        "semantic": "YOUR_VALUE",
        "comment": "YOUR_SINGLE_LINE_COMMENT"
        }}
    """
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1028,
            response_format={"type": "json_object"} 
        )
        
        raw_json = response.choices[0].message.content.strip()
        
        if raw_json.startswith("```"):
            raw_json = raw_json.strip("`").removeprefix("json").strip()
            
        parsed_data = SemanticResponse.model_validate_json(raw_json)
        comment = parsed_data.comment.strip().lower()
       
        semantic =  parsed_data.semantic.lower().strip().lower()

        return semantic, comment
        
    except Exception as e:
        print(f"[LLM ERROR on {label1}-{label2}]: {e}")
        return False, None


def generate_and_insert_edges(conn: Any, threshold_dist: float = 10.0, outliers_dist: float = 0.1) -> int:
    """
    Generates edges, commits to DuckDB, and logs the results.
    Strictly filters out node pairs with distance 0.0 or identical labels.
    """
    conn.execute("TRUNCATE edges;")
    nodes = conn.execute("SELECT id, label, color, material, shape, x, y, z, x_min, x_max, y_min, y_max, z_min, z_max FROM nodes").fetchall()
    
    if not nodes:
        print("[DEBUG] No nodes found in the 'nodes' table.")
        return 0

    edges_to_insert = []
    valid_edges_count = 0
    rejected_edges_count = 0
    
    for n1, n2 in combinations(nodes, 2):
        # 1. Complete unpacking
        id1, lbl1, c1, m1, s1, x1, y1, z1, x_min1, x_max1, y_min1, y_max1, z_min1, z_max1 = n1
        id2, lbl2, c2, m2, s2, x2, y2, z2, x_min2, x_max2, y_min2, y_max2, z_min2, z_max2 = n2

        # 2. Safe distance check to avoid zero-distance pairs
        if id1 == id2: 
            continue

        # 3. Canonical ordering (undirected graph)
        # Guarantees that source_node_id (id1) is always greater than target_node_id (id2).
        # This eliminates any symmetric edges and respects the CHECK constraint of the DB.
        if id1 < id2:
            id1, id2 = id2, id1
            lbl1, lbl2 = lbl2, lbl1
            x1, x2 = x2, x1
            y1, y2 = y2, y1
            z1, z2 = z2, z1
            x_min1, x_max1, y_min1, y_max1, z_min1, z_max1, x_min2, x_max2, y_min2, y_max2, z_min2, z_max2 = (
                x_min2, x_max2, y_min2, y_max2, z_min2, z_max2, x_min1, x_max1, y_min1, y_max1, z_min1, z_max1
            )

        # 4. Packing of variables for the utility functions
        pos1 = (x1, y1, z1)
        pos2 = (x2, y2, z2)
        bbox1 = (x_min1, x_max1, y_min1, y_max1, z_min1, z_max1)
        bbox2 = (x_min2, x_max2, y_min2, y_max2, z_min2, z_max2)

        # 5. Call the spatial relation utility function
        relation_spatial = check_spatial_relation(
            pos1, 
            pos2, 
            bbox1, 
            bbox2, 
            threshold_dist=threshold_dist, 
            outliers_dist=outliers_dist
        )

        relation_semantic = 'none'
        relation_c = ""

        if relation_spatial == 'none' and relation_semantic == 'none':
            print(f"[DEBUG] Relation rejected by LLM: {lbl1} <{relation_c}> {lbl2}")
            rejected_edges_count += 1
            continue 
            
        edges_to_insert.append((id1, id2, f"[relation_spatial][relation_semantic]", relation_spatial, relation_semantic, relation_c))
        valid_edges_count += 1
        print(f"[DEBUG] Relation accepted by LLM: {lbl1} <-{relation_c}-> {lbl2}")

    print(f"[DEBUG] Valid edges: {valid_edges_count} | Total rejected pairs: {rejected_edges_count}")
    print(f"[DEBUG] Edges ready for insertion: {len(edges_to_insert)}")

    if edges_to_insert:
        query = """
            INSERT INTO edges (source_node_id, target_node_id, label, spatial, semantic, description)
            VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING
        """
        conn.executemany(query, edges_to_insert)
        
        try:
            conn.commit()
            print("[DEBUG] Data successfully committed to DuckDB.")
        except Exception as e:
            print(f"[DEBUG] No commit needed or commit error: {e}")
        
    return len(edges_to_insert)


def sql_sanitization(raw_content: str) -> str:
    """
    Extracts the clean SQL query from the raw LLM output,
    removing markdown code blocks and any surrounding text.
    """
    # Look for text wrapped inside ```sql ... ```
    sql_match = re.search(r"```sql\s*(.*?)\s*```", raw_content, re.DOTALL | re.IGNORECASE)
    
    if not sql_match:
        # Fallback: look for text wrapped inside generic ``` ... ```
        sql_match = re.search(r"```\s*(.*?)\s*```", raw_content, re.DOTALL)
        
    if sql_match:
        sql_clean = sql_match.group(1).strip()
    else:
        sql_clean = raw_content.strip()
    
    # Safety cut: remove any conversational filler left before the SELECT keyword
    if "SELECT" in sql_clean.upper():
        start_idx = sql_clean.upper().find("SELECT")
        sql_clean = sql_clean[start_idx:]
        
    return sql_clean


def generate_graph(df_nodes: pd.DataFrame, df_edges: pd.DataFrame, save_path: str):
    """
    Generates a 3D graph from the given nodes and edges DataFrames.
    """
    G = nx.from_pandas_edgelist(df_edges, edge_attr="label", source="source_node_id", 
    target="target_node_id",create_using=nx.DiGraph())

    nodes_att = df_nodes.set_index('id').to_dict('index')
    nx.set_node_attributes(G, nodes_att)

    fig = plt.figure(figsize=(12, 12), dpi=300)
    ax = fig.add_subplot(111, projection='3d')

    pos = nx.spring_layout(G, dim=3, k=5.0, iterations=300, seed=42)

    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]
    node_z = [pos[node][2] for node in G.nodes()]

    ax.scatter(
        node_x, node_y, node_z,
        s=40,
        c='#4A90E2',
        edgecolors='black',
        linewidths=1.5,
        alpha=0.9
    )

    for edge in G.edges():
        edge_x = [pos[edge[0]][0], pos[edge[1]][0]]
        edge_y = [pos[edge[0]][1], pos[edge[1]][1]]
        edge_z = [pos[edge[0]][2], pos[edge[1]][2]]
        
        ax.plot(
            edge_x, edge_y, edge_z,
            color='#7F8C8D',
            linewidth=1,
            alpha=0.7
        )

    for node in G.nodes():
        node_label = G.nodes[node].get('label', str(node))
        ax.text(
            pos[node][0], pos[node][1], pos[node][2] + 0.05, 
            s=node_label,
            fontsize=8,
            fontfamily='sans-serif',
            fontweight='bold',
            color='black',
            ha='center'
        )

    ax.set_xlabel('X [m-relative]')
    ax.set_ylabel('Y [m-relative]')
    ax.set_zlabel('Z [m-relative]')
    ax.grid(True)

    max_range = max(max(node_x) - min(node_x), max(node_y) - min(node_y), max(node_z) - min(node_z)) / 2.0
    mid_x = (max(node_x) + min(node_x)) * 0.5
    mid_y = (max(node_y) + min(node_y)) * 0.5
    mid_z = (max(node_z) + min(node_z)) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    ax.set_box_aspect([1, 1, 1])
    
    c = sum([1 for _ in Path(save_path).glob("graph_*.pdf")]) + 1
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/graph_{c}.pdf", format='pdf', bbox_inches='tight', transparent=True)
    plt.savefig(f"{save_path}/graph_{c}.png", format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    edge_x_list = []
    edge_y_list = []
    edge_z_list = []
    
    for edge in G.edges():
        edge_x_list.extend([pos[edge[0]][0], pos[edge[1]][0], None])
        edge_y_list.extend([pos[edge[0]][1], pos[edge[1]][1], None])
        edge_z_list.extend([pos[edge[0]][2], pos[edge[1]][2], None])

    edge_trace = go.Scatter3d(
        x=edge_x_list, y=edge_y_list, z=edge_z_list,
        mode='lines',
        line=dict(color='#7F8C8D', width=2),
        hoverinfo='none'
    )

    node_labels = [G.nodes[n].get('label', str(n)) for n in G.nodes()]
    node_trace = go.Scatter3d(
        x=node_x, y=node_y, z=node_z,
        mode='markers+text',
        marker=dict(size=4, color='#4A90E2', line=dict(color='black', width=1)),
        text=node_labels,
        textposition="top center",
        hoverinfo='text'
    )

    fig_web = go.Figure(data=[edge_trace, node_trace])
    fig_web.update_layout(
        scene=dict(
            xaxis_title='X [m-relative]',
            yaxis_title='Y [m-relative]',
            zaxis_title='Z [m-relative]',
            aspectmode='data'
        ),
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=0)
    )
    
    fig_web.write_html(f"{save_path}/graph_{c}.html")

    return G