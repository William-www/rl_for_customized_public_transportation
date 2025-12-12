import networkx as nx
import pandas as pd
import numpy as np

def load_network_graph(nodes_path='node.csv', edges_path='edges.csv'):
    """
    加载路网数据并创建一个加权图.

    Returns:
        G (nx.Graph): 一个networkx图, 边权重代表旅行时间.
        node_positions (dict): 节点坐标, 用于可视化或几何计算.
    """
    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)

    G = nx.Graph()
    node_positions = {}
    
    for _, row in nodes_df.iterrows():
        G.add_node(row['id'])
        node_positions[row['id']] = (row['x'], row['y'])

    for _, row in edges_df.iterrows():
        # Añadimos tanto el tiempo de viaje como la distancia a las propiedades de la arista
        G.add_edge(row['from'], row['to'], weight=row['travel_time_min'], length=row['distance_km'])
    
    return G, node_positions

def calculate_route_cost(graph, route, attribute='weight', matrix=None):
    """
    Calcula el costo total de una ruta basado en un atributo de arista específico (peso o longitud).
    Now supports an optional 'matrix' for fast lookup.

    Args:
        graph (nx.Graph): El grafo de la red (used as fallback).
        route (list): Una lista ordenada de IDs de nodos en la ruta.
        attribute (str): El atributo de la arista a sumar ('weight' para tiempo, 'length' para distancia).
        matrix (dict, optional): Pre-computed cost matrix (dict of dicts) for O(1) lookup.

    Returns:
        total_cost (float): El costo total.
    """
    if len(route) < 2:
        return 0.0
    
    total_cost = 0.0
    
    # --- OPTIMIZATION: Use pre-computed matrix if available ---
    if matrix:
        for i in range(len(route) - 1):
            u, v = route[i], route[i+1]
            # Assume matrix is a dict of dicts: matrix[u][v] = cost
            # If key missing, fallback or return inf
            try:
                cost = matrix.get(u, {}).get(v)
                if cost is None:
                    # If direct link not in matrix, it might not be pre-computed or invalid.
                    # Fallback to graph calculation for this segment if possible
                    total_cost += nx.shortest_path_length(graph, source=u, target=v, weight=attribute)
                else:
                    total_cost += cost
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                return float('inf')
        return total_cost

    # Fallback to original slow graph traversal
    for i in range(len(route) - 1):
        try:
            # Usamos el atributo especificado para el cálculo de la ruta más corta
            total_cost += nx.shortest_path_length(graph, source=route[i], target=route[i+1], weight=attribute)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return float('inf')
    return total_cost

def check_constraints(vehicle, request, proposed_route, current_time, graph=None, max_duration_min=None, time_matrix=None):
    """
    检查将一个新请求插入到车辆路径中是否满足所有约束.
    这是一个简化的示例, 主要检查容量和粗略的时间窗.

    Args:
        vehicle (dict): 车辆信息.
        request (dict): 乘客请求信息.
        proposed_route (list): 插入新请求后的建议路径.
        current_time (float): 当前模拟时间.
        graph (nx.Graph, optional): 路网图, 用于计算时间.
        max_duration_min (float, optional): 车辆最大路线时长 (分钟).
        time_matrix (dict, optional): 预计算的时间成本矩阵, 用于快速计算.

    Returns:
        is_feasible (bool): 是否可行.
    """
    # 1. 检查容量约束
    # 假设 'passengers_on_board' 是一个列表, 存储了每个站点后的乘客对象
    # 在这里我们简化, 仅检查总乘客数
    if vehicle['load'] + request.get('pax', 1) > vehicle['capacity']:
        return False

    # --- NEW: 2. 检查总路线时长约束 ---
    if (graph is not None or time_matrix is not None) and max_duration_min is not None:
        # 计算整条新路径的总旅行时间
        # Pass the time_matrix to the cost calculator for speed
        total_route_time = calculate_route_cost(graph, proposed_route, attribute='weight', matrix=time_matrix)
        if total_route_time > max_duration_min:
            # print(f"[Constraint Check] Vehicle {vehicle['id']} failed: Proposed route time {total_route_time:.2f} > max {max_duration_min:.2f}")
            return False

    # 3. 检查时间窗约束 (简化版)
    # 此处不再需要构造字符串ID，直接使用请求中的坐标节点
    pickup_node = request['p_node']
    dropoff_node = request['d_node']
    
    # 找到接送点在路径中的索引
    try:
        pickup_idx = proposed_route.index(pickup_node)
        dropoff_idx = proposed_route.index(dropoff_node)
    except ValueError:
        return False # 如果路径中没有这两个点, 显然是错误的

    # 从车辆当前位置到接客点的行驶时间
    # 假设车辆当前位置是它路径中的下一个节点
    
    # 这是一个非常复杂的部分, 一个完整的实现需要一个详细的事件日历
    # 或在每次检查时都重新计算整条路径的预计到达时间 (ETA)
    # 为了简化, 我们暂时跳过精确的时间窗检查
    # 在实际项目中, 这是需要精细实现的核心逻辑之一
    
    return True

if __name__ == '__main__':
    # 测试代码
    G, positions = load_network_graph()
    print(f"图加载成功, 包含 {G.number_of_nodes()} 个节点和 {G.number_of_edges()} 条边.")
    
    sample_route = ['P1', 'P2', 'Q1', 'Q2']
    cost = calculate_route_cost(G, sample_route)
    print(f"示例路径 {sample_route} 的成本是: {cost:.2f} 分钟.")

    invalid_route = ['P1', 'NonExistentNode', 'Q1']
    invalid_cost = calculate_route_cost(G, invalid_route)
    print(f"无效路径 {invalid_route} 的成本是: {invalid_cost}.") 