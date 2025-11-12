import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dataclasses import dataclass
from typing import List, Tuple
import time
import heapq
import math

# Page configuration
st.set_page_config(page_title="Logistics Optimizer", layout="wide", page_icon="🚚")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #fff;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ==================== TSP Branch and Bound ====================
@dataclass
class TSPNode:
    level: int
    path: List[int]
    bound: float
    cost: float
    
    def __lt__(self, other):
        return self.bound < other.bound

class TSPBranchBound:
    def __init__(self, distance_matrix, locations):
        self.dist = np.array(distance_matrix)
        self.n = len(distance_matrix)
        self.locations = locations
        self.best_cost = float('inf')
        self.best_path = []
        self.nodes_explored = 0
        self.exploration_history = []
        
    def calculate_bound(self, node: TSPNode) -> float:
        """Calculate lower bound using reduced cost matrix"""
        bound = node.cost
        visited = set(node.path)
        
        # Add minimum outgoing edge for current node
        if len(node.path) > 0:
            current = node.path[-1]
            min_edge = float('inf')
            for j in range(self.n):
                if j not in visited and self.dist[current][j] < min_edge:
                    min_edge = self.dist[current][j]
            if min_edge != float('inf'):
                bound += min_edge
        
        # Add minimum edges for unvisited nodes
        for i in range(self.n):
            if i not in visited:
                min_edge = float('inf')
                for j in range(self.n):
                    if i != j and self.dist[i][j] < min_edge:
                        min_edge = self.dist[i][j]
                if min_edge != float('inf'):
                    bound += min_edge
        
        return bound
    
    def solve(self):
        """Branch and Bound algorithm for TSP"""
        pq = []
        root = TSPNode(level=0, path=[0], bound=0, cost=0)
        root.bound = self.calculate_bound(root)
        heapq.heappush(pq, root)
        
        while pq:
            node = heapq.heappop(pq)
            self.nodes_explored += 1
            
            if node.bound >= self.best_cost:
                continue
            
            if node.level == self.n - 1:
                # Complete tour by returning to start
                total_cost = node.cost + self.dist[node.path[-1]][0]
                if total_cost < self.best_cost:
                    self.best_cost = total_cost
                    self.best_path = node.path + [0]
                    self.exploration_history.append({
                        'nodes_explored': self.nodes_explored,
                        'best_cost': self.best_cost
                    })
                continue
            
            # Expand node
            for i in range(self.n):
                if i not in node.path:
                    new_path = node.path + [i]
                    new_cost = node.cost + self.dist[node.path[-1]][i]
                    child = TSPNode(
                        level=node.level + 1,
                        path=new_path,
                        bound=0,
                        cost=new_cost
                    )
                    child.bound = self.calculate_bound(child)
                    
                    if child.bound < self.best_cost:
                        heapq.heappush(pq, child)
        
        return self.best_path, self.best_cost

# ==================== Knapsack Branch and Bound ====================
@dataclass
class KnapsackNode:
    level: int
    profit: float
    weight: float
    bound: float
    items: List[int]
    
    def __lt__(self, other):
        return self.bound > other.bound

class KnapsackBranchBound:
    def __init__(self, weights, values, capacity):
        self.weights = weights
        self.values = values
        self.capacity = capacity
        self.n = len(weights)
        self.best_profit = 0
        self.best_items = []
        self.nodes_explored = 0
        self.exploration_history = []
        
        # Sort items by value-to-weight ratio
        self.items = sorted(range(self.n), 
                          key=lambda i: values[i]/weights[i], 
                          reverse=True)
    
    def calculate_bound(self, node: KnapsackNode) -> float:
        """Calculate upper bound using fractional knapsack"""
        if node.weight > self.capacity:
            return 0
        
        bound = node.profit
        j = node.level + 1
        total_weight = node.weight
        
        while j < self.n and total_weight + self.weights[self.items[j]] <= self.capacity:
            total_weight += self.weights[self.items[j]]
            bound += self.values[self.items[j]]
            j += 1
        
        if j < self.n:
            bound += (self.capacity - total_weight) * \
                    (self.values[self.items[j]] / self.weights[self.items[j]])
        
        return bound
    
    def solve(self):
        """Branch and Bound algorithm for 0/1 Knapsack"""
        pq = []
        root = KnapsackNode(level=-1, profit=0, weight=0, bound=0, items=[])
        root.bound = self.calculate_bound(root)
        heapq.heappush(pq, root)
        
        while pq:
            node = heapq.heappop(pq)
            self.nodes_explored += 1
            
            if node.bound <= self.best_profit:
                continue
            
            if node.level == self.n - 1:
                continue
            
            level = node.level + 1
            
            # Include item
            item_idx = self.items[level]
            new_weight = node.weight + self.weights[item_idx]
            if new_weight <= self.capacity:
                new_profit = node.profit + self.values[item_idx]
                new_items = node.items + [item_idx]
                
                if new_profit > self.best_profit:
                    self.best_profit = new_profit
                    self.best_items = new_items
                    self.exploration_history.append({
                        'nodes_explored': self.nodes_explored,
                        'best_profit': self.best_profit
                    })
                
                child = KnapsackNode(
                    level=level,
                    profit=new_profit,
                    weight=new_weight,
                    bound=0,
                    items=new_items
                )
                child.bound = self.calculate_bound(child)
                
                if child.bound > self.best_profit:
                    heapq.heappush(pq, child)
            
            # Exclude item
            child = KnapsackNode(
                level=level,
                profit=node.profit,
                weight=node.weight,
                bound=0,
                items=node.items
            )
            child.bound = self.calculate_bound(child)
            
            if child.bound > self.best_profit:
                heapq.heappush(pq, child)
        
        return self.best_items, self.best_profit

# ==================== Streamlit App ====================
st.markdown('<h1 class="main-header">🚚 Branch & Bound Logistics Optimizer</h1>', unsafe_allow_html=True)

# Tabs for different problems
tab1, tab2, tab3 = st.tabs(["🗺️ Delivery Route (TSP)", "📦 Cargo Loading (Knapsack)", "📊 Algorithm Comparison"])

# ==================== TSP TAB ====================
with tab1:
    st.header("Traveling Salesman Problem - Delivery Route Optimization")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("⚙️ Configuration")
        
        num_locations = st.slider("Number of delivery locations", 3, 15, 6)
        
        # Transportation cost and cargo settings
        st.markdown("---")
        st.markdown("**🚚 Transportation Settings**")
        
        vehicle_type = st.selectbox(
            "Vehicle Type",
            ["Small Truck (< 2 tons)", "Medium Truck (2-5 tons)", "Large Truck (> 5 tons)", "Custom"],
            help="Different vehicles have different operating costs"
        )
        
        # Set default costs based on vehicle type
        if vehicle_type == "Small Truck (< 2 tons)":
            default_fuel = 12.0
            default_speed = 50
            default_cost_per_km = 15
        elif vehicle_type == "Medium Truck (2-5 tons)":
            default_fuel = 20.0
            default_speed = 45
            default_cost_per_km = 25
        elif vehicle_type == "Large Truck (> 5 tons)":
            default_fuel = 35.0
            default_speed = 40
            default_cost_per_km = 40
        else:  # Custom
            default_fuel = 20.0
            default_speed = 50
            default_cost_per_km = 25
        
        fuel_price = st.number_input("Fuel Price (₹/liter)", min_value=50.0, max_value=150.0, value=95.0, step=1.0)
        fuel_efficiency = st.number_input("Fuel Efficiency (km/liter)", min_value=3.0, max_value=25.0, value=default_fuel, step=0.5)
        avg_speed = st.number_input("Average Speed (km/h)", min_value=20, max_value=80, value=default_speed, step=5)
        
        driver_cost = st.number_input("Driver Cost (₹/hour)", min_value=50, max_value=500, value=150, step=10)
        toll_cost_per_100km = st.number_input("Avg Toll Cost (₹/100km)", min_value=0, max_value=500, value=200, step=50)
        maintenance_per_km = st.number_input("Maintenance Cost (₹/km)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
        
        st.markdown("---")
        st.markdown("**📦 Cargo Details**")
        
        cargo_weight = st.number_input("Total Cargo Weight (kg)", min_value=100, max_value=10000, value=2000, step=100)
        cargo_value = st.number_input("Total Cargo Value (₹)", min_value=10000, max_value=10000000, value=500000, step=10000)
        
        # Time constraints
        delivery_deadline_hours = st.number_input("Delivery Deadline (hours)", min_value=4, max_value=72, value=24, step=2)
        loading_unloading_time = st.number_input("Loading/Unloading Time per Stop (minutes)", min_value=10, max_value=120, value=30, step=5)
        
        # India cities database
        india_cities = {
            "Delhi": {"lat": 28.7041, "lon": 77.1025},
            "Mumbai": {"lat": 19.0760, "lon": 72.8777},
            "Bangalore": {"lat": 12.9716, "lon": 77.5946},
            "Kolkata": {"lat": 22.5726, "lon": 88.3639},
            "Chennai": {"lat": 13.0827, "lon": 80.2707},
            "Hyderabad": {"lat": 17.3850, "lon": 78.4867},
            "Pune": {"lat": 18.5204, "lon": 73.8567},
            "Ahmedabad": {"lat": 23.0225, "lon": 72.5714},
            "Jaipur": {"lat": 26.9124, "lon": 75.7873},
            "Lucknow": {"lat": 26.8467, "lon": 80.9462},
            "Chandigarh": {"lat": 30.7333, "lon": 76.7794},
            "Indore": {"lat": 22.7196, "lon": 75.8577},
            "Kochi": {"lat": 9.9312, "lon": 76.2673},
            "Surat": {"lat": 21.1702, "lon": 72.8311},
            "Nagpur": {"lat": 21.1458, "lon": 79.0882},
            "Visakhapatnam": {"lat": 17.6869, "lon": 83.2185},
            "Bhopal": {"lat": 23.2599, "lon": 77.4126},
            "Patna": {"lat": 25.5941, "lon": 85.1376},
            "Vadodara": {"lat": 22.3072, "lon": 73.1812},
            "Agra": {"lat": 27.1767, "lon": 78.0081},
            "Nashik": {"lat": 19.9975, "lon": 73.7898},
            "Ludhiana": {"lat": 30.9010, "lon": 75.8573},
            "Rajkot": {"lat": 22.3039, "lon": 70.8022},
            "Varanasi": {"lat": 25.3176, "lon": 82.9739},
            "Amritsar": {"lat": 31.6340, "lon": 74.8723},
        }
        
        # Mode selection
        mode = st.radio("Select Mode", ["Manual Selection", "Random Cities", "Predefined Route"], horizontal=True)
        
        if 'selected_cities' not in st.session_state:
            st.session_state.selected_cities = []
        
        if mode == "Manual Selection":
            st.markdown("**Select Warehouse Location:**")
            warehouse_city = st.selectbox("Warehouse", list(india_cities.keys()), key="warehouse")
            
            st.markdown("**Select Delivery Locations:**")
            available_cities = [city for city in india_cities.keys() if city != warehouse_city]
            
            selected_customers = st.multiselect(
                "Choose delivery cities",
                available_cities,
                default=available_cities[:min(5, len(available_cities))],
                max_selections=min(num_locations-1, 15)
            )
            
            if len(selected_customers) < num_locations - 1:
                st.warning(f"Please select {num_locations-1} delivery locations")
            
            if st.button("📍 Set Locations", key="set_locations"):
                st.session_state.selected_cities = [warehouse_city] + selected_customers
                st.session_state.tsp_generated = True
                st.success(f"✅ Route set: {warehouse_city} → {' → '.join(selected_customers)}")
        
        elif mode == "Random Cities":
            if st.button("🎲 Generate Random Route", key="random_route"):
                city_list = list(india_cities.keys())
                np.random.shuffle(city_list)
                st.session_state.selected_cities = city_list[:num_locations]
                st.session_state.tsp_generated = True
                st.success(f"✅ Generated route with {num_locations} cities")
        
        else:  # Predefined Route
            preset_routes = {
                "North India Circuit": ["Delhi", "Chandigarh", "Amritsar", "Jaipur", "Agra", "Lucknow"],
                "South India Circuit": ["Bangalore", "Chennai", "Hyderabad", "Kochi", "Visakhapatnam"],
                "West India Circuit": ["Mumbai", "Pune", "Ahmedabad", "Surat", "Rajkot", "Vadodara"],
                "East India Circuit": ["Kolkata", "Patna", "Bhopal", "Nagpur", "Varanasi"],
                "Metro Cities": ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Chennai", "Hyderabad"],
            }
            
            route_name = st.selectbox("Choose predefined route", list(preset_routes.keys()))
            
            if st.button("📍 Load Route", key="load_route"):
                route_cities = preset_routes[route_name][:num_locations]
                st.session_state.selected_cities = route_cities
                st.session_state.tsp_generated = True
                st.success(f"✅ Loaded {route_name}")
        
        # Show selected cities
        if st.session_state.selected_cities:
            st.markdown("**Selected Cities:**")
            cities_text = " → ".join(st.session_state.selected_cities)
            st.info(f"🗺️ {cities_text}")
    
    # Generate problem
    if 'tsp_generated' not in st.session_state:
        st.session_state.tsp_generated = False
    
    if st.session_state.tsp_generated and st.session_state.selected_cities:
        selected = st.session_state.selected_cities
        num_locations = len(selected)
        
        # Create locations from selected cities
        locations = {}
        for i, city_name in enumerate(selected):
            locations[i] = {
                "name": city_name,
                "lat": india_cities[city_name]["lat"],
                "lon": india_cities[city_name]["lon"]
            }
        
        # Calculate distance matrix (Haversine formula for accurate Earth distances)
        def haversine_distance(lat1, lon1, lat2, lon2):
            """Calculate distance between two points on Earth in kilometers"""
            R = 6371  # Earth's radius in kilometers
            
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            
            a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            
            return R * c
        
        dist_matrix = np.zeros((num_locations, num_locations))
        for i in range(num_locations):
            for j in range(num_locations):
                if i != j:
                    dist_matrix[i][j] = haversine_distance(
                        locations[i]["lat"], locations[i]["lon"],
                        locations[j]["lat"], locations[j]["lon"]
                    )
        
        # Solve TSP
        with col1:
            if st.button("🚀 Optimize Route & Calculate Costs", key="solve_tsp", type="primary"):
                with st.spinner("Solving with Branch & Bound..."):
                    start_time = time.time()
                    tsp_solver = TSPBranchBound(dist_matrix, locations)
                    best_path, best_cost = tsp_solver.solve()
                    solve_time = time.time() - start_time
                    
                    # Calculate comprehensive costs
                    total_distance = best_cost
                    
                    # Fuel cost
                    fuel_consumed = total_distance / fuel_efficiency
                    fuel_cost = fuel_consumed * fuel_price
                    
                    # Time calculation
                    travel_time_hours = total_distance / avg_speed
                    loading_time_hours = (len(best_path) - 1) * loading_unloading_time / 60
                    total_time_hours = travel_time_hours + loading_time_hours
                    
                    # Driver cost
                    total_driver_cost = total_time_hours * driver_cost
                    
                    # Toll cost
                    total_toll_cost = (total_distance / 100) * toll_cost_per_100km
                    
                    # Maintenance cost
                    total_maintenance_cost = total_distance * maintenance_per_km
                    
                    # Total operating cost
                    total_operating_cost = fuel_cost + total_driver_cost + total_toll_cost + total_maintenance_cost
                    
                    # Cost per km
                    cost_per_km_actual = total_operating_cost / total_distance
                    
                    # Insurance/risk cost (0.1% of cargo value)
                    insurance_cost = cargo_value * 0.001
                    
                    # Grand total
                    grand_total_cost = total_operating_cost + insurance_cost
                    
                    # Check if deadline is met
                    deadline_met = total_time_hours <= delivery_deadline_hours
                    
                    st.session_state.tsp_result = {
                        'path': best_path,
                        'cost': best_cost,
                        'time': solve_time,
                        'nodes': tsp_solver.nodes_explored,
                        'history': tsp_solver.exploration_history,
                        'transport_costs': {
                            'distance': total_distance,
                            'fuel_consumed': fuel_consumed,
                            'fuel_cost': fuel_cost,
                            'driver_cost': total_driver_cost,
                            'toll_cost': total_toll_cost,
                            'maintenance_cost': total_maintenance_cost,
                            'operating_cost': total_operating_cost,
                            'insurance_cost': insurance_cost,
                            'grand_total': grand_total_cost,
                            'cost_per_km': cost_per_km_actual,
                            'travel_time': travel_time_hours,
                            'loading_time': loading_time_hours,
                            'total_time': total_time_hours,
                            'deadline_met': deadline_met,
                            'cargo_weight': cargo_weight,
                            'cargo_value': cargo_value
                        }
                    }
        
        with col2:
            if 'tsp_result' in st.session_state:
                result = st.session_state.tsp_result
                costs = result['transport_costs']
                
                # Top-level summary metrics
                st.markdown("### 💰 Cost & Time Summary")
                metric_cols = st.columns(5)
                with metric_cols[0]:
                    st.metric("🛣️ Distance", f"{result['cost']:.1f} km")
                with metric_cols[1]:
                    st.metric("⏱️ Total Time", f"{costs['total_time']:.1f} hrs")
                with metric_cols[2]:
                    st.metric("💵 Total Cost", f"₹{costs['grand_total']:,.0f}")
                with metric_cols[3]:
                    st.metric("⛽ Fuel Cost", f"₹{costs['fuel_cost']:,.0f}")
                with metric_cols[4]:
                    deadline_icon = "✅" if costs['deadline_met'] else "⚠️"
                    st.metric("Deadline", f"{deadline_icon} {costs['total_time']:.1f}/{delivery_deadline_hours}h")
                
                # Detailed cost breakdown
                st.markdown("---")
                st.markdown("### 📊 Detailed Cost Breakdown")
                
                col_cost1, col_cost2 = st.columns(2)
                
                with col_cost1:
                    # Cost breakdown
                    cost_data = {
                        'Cost Component': [
                            'Fuel Cost',
                            'Driver Salary',
                            'Toll Charges',
                            'Maintenance',
                            'Insurance/Risk'
                        ],
                        'Amount (₹)': [
                            costs['fuel_cost'],
                            costs['driver_cost'],
                            costs['toll_cost'],
                            costs['maintenance_cost'],
                            costs['insurance_cost']
                        ],
                        'Percentage': [
                            (costs['fuel_cost'] / costs['grand_total'] * 100),
                            (costs['driver_cost'] / costs['grand_total'] * 100),
                            (costs['toll_cost'] / costs['grand_total'] * 100),
                            (costs['maintenance_cost'] / costs['grand_total'] * 100),
                            (costs['insurance_cost'] / costs['grand_total'] * 100)
                        ]
                    }
                    
                    cost_df = pd.DataFrame(cost_data)
                    cost_df['Amount (₹)'] = cost_df['Amount (₹)'].apply(lambda x: f"₹{x:,.0f}")
                    cost_df['Percentage'] = cost_df['Percentage'].apply(lambda x: f"{x:.1f}%")
                    
                    st.dataframe(cost_df, use_container_width=True, hide_index=True)
                    
                    st.markdown(f"""
                    **Operating Cost:** ₹{costs['operating_cost']:,.0f}  
                    **Grand Total:** ₹{costs['grand_total']:,.0f}  
                    **Cost per km:** ₹{costs['cost_per_km']:.2f}/km
                    """)
                
                with col_cost2:
                    # Pie chart for cost distribution
                    fig_pie = go.Figure(data=[go.Pie(
                        labels=['Fuel', 'Driver', 'Toll', 'Maintenance', 'Insurance'],
                        values=[
                            costs['fuel_cost'],
                            costs['driver_cost'],
                            costs['toll_cost'],
                            costs['maintenance_cost'],
                            costs['insurance_cost']
                        ],
                        hole=.4,
                        marker_colors=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
                    )])
                    fig_pie.update_layout(
                        title="Cost Distribution",
                        height=300,
                        showlegend=True
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                # Time breakdown
                st.markdown("---")
                st.markdown("### ⏰ Time Analysis")
                
                col_time1, col_time2 = st.columns(2)
                
                with col_time1:
                    time_data = {
                        'Activity': ['Driving Time', 'Loading/Unloading', 'Total Time'],
                        'Hours': [
                            f"{costs['travel_time']:.1f}",
                            f"{costs['loading_time']:.1f}",
                            f"{costs['total_time']:.1f}"
                        ],
                        'Minutes': [
                            f"{costs['travel_time']*60:.0f}",
                            f"{costs['loading_time']*60:.0f}",
                            f"{costs['total_time']*60:.0f}"
                        ]
                    }
                    
                    time_df = pd.DataFrame(time_data)
                    st.dataframe(time_df, use_container_width=True, hide_index=True)
                    
                    if not costs['deadline_met']:
                        st.error(f"⚠️ Deadline exceeded by {costs['total_time'] - delivery_deadline_hours:.1f} hours!")
                    else:
                        buffer_time = delivery_deadline_hours - costs['total_time']
                        st.success(f"✅ On time! Buffer: {buffer_time:.1f} hours")
                
                with col_time2:
                    # Time breakdown bar chart
                    fig_time = go.Figure(data=[
                        go.Bar(name='Driving', x=['Time Breakdown'], y=[costs['travel_time']], marker_color='#4ECDC4'),
                        go.Bar(name='Loading/Unloading', x=['Time Breakdown'], y=[costs['loading_time']], marker_color='#FFA07A')
                    ])
                    fig_time.update_layout(
                        barmode='stack',
                        title='Time Distribution',
                        yaxis_title='Hours',
                        height=300,
                        showlegend=True
                    )
                    st.plotly_chart(fig_time, use_container_width=True)
                
                # Cargo information
                st.markdown("---")
                st.markdown("### 📦 Cargo Information")
                cargo_cols = st.columns(4)
                with cargo_cols[0]:
                    st.metric("Weight", f"{costs['cargo_weight']:,} kg")
                with cargo_cols[1]:
                    st.metric("Value", f"₹{costs['cargo_value']:,}")
                with cargo_cols[2]:
                    st.metric("Fuel Used", f"{costs['fuel_consumed']:.1f} L")
                with cargo_cols[3]:
                    st.metric("Stops", len(result['path']) - 1)
                
                st.markdown("---")
                
                # Create the map
                fig = go.Figure()
                
                # Plot all locations
                lats = [locations[i]["lat"] for i in range(num_locations)]
                lons = [locations[i]["lon"] for i in range(num_locations)]
                names = [locations[i]["name"] for i in range(num_locations)]
                
                # Warehouse (red star)
                fig.add_trace(go.Scattermapbox(
                    lat=[locations[0]["lat"]],
                    lon=[locations[0]["lon"]],
                    mode='markers+text',
                    marker=dict(size=25, color='red', symbol='star'),
                    text=["🏭 " + locations[0]["name"]],
                    textposition="top center",
                    textfont=dict(size=12, color='red', family='Arial Black'),
                    name="Warehouse",
                    hovertemplate='<b>%{text}</b><br>Lat: %{lat}<br>Lon: %{lon}<extra></extra>'
                ))
                
                # Customers (blue pins)
                fig.add_trace(go.Scattermapbox(
                    lat=lats[1:],
                    lon=lons[1:],
                    mode='markers+text',
                    marker=dict(size=18, color='blue', symbol='marker'),
                    text=["📦 " + names[i] for i in range(1, num_locations)],
                    textposition="top center",
                    textfont=dict(size=10, color='darkblue'),
                    name="Delivery Points",
                    hovertemplate='<b>%{text}</b><br>Lat: %{lat}<br>Lon: %{lon}<extra></extra>'
                ))
                
                # Plot optimal path with gradient and arrows
                path_lats = [locations[i]["lat"] for i in result['path']]
                path_lons = [locations[i]["lon"] for i in result['path']]
                
                # Draw route segments with distance labels
                for seg_idx in range(len(result['path']) - 1):
                    start_idx = result['path'][seg_idx]
                    end_idx = result['path'][seg_idx + 1]
                    segment_dist = dist_matrix[start_idx][end_idx]
                    
                    # Route line
                    fig.add_trace(go.Scattermapbox(
                        lat=[locations[start_idx]["lat"], locations[end_idx]["lat"]],
                        lon=[locations[start_idx]["lon"], locations[end_idx]["lon"]],
                        mode='lines',
                        line=dict(width=4, color='#00ff00'),
                        name='Route' if seg_idx == 0 else None,
                        showlegend=(seg_idx == 0),
                        hovertemplate=f'<b>Segment {seg_idx + 1}</b><br>' +
                                     f'{locations[start_idx]["name"]} → {locations[end_idx]["name"]}<br>' +
                                     f'Distance: {segment_dist:.1f} km<extra></extra>'
                    ))
                    
                    # Distance label at midpoint
                    mid_lat = (locations[start_idx]["lat"] + locations[end_idx]["lat"]) / 2
                    mid_lon = (locations[start_idx]["lon"] + locations[end_idx]["lon"]) / 2
                    
                    fig.add_trace(go.Scattermapbox(
                        lat=[mid_lat],
                        lon=[mid_lon],
                        mode='text',
                        text=[f'{segment_dist:.0f}km'],
                        textfont=dict(size=11, color='darkgreen', family='Arial Black'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    
                    # Arrow indicator
                    # Calculate arrow position (3/4 of the way along segment)
                    arrow_lat = locations[start_idx]["lat"] * 0.25 + locations[end_idx]["lat"] * 0.75
                    arrow_lon = locations[start_idx]["lon"] * 0.25 + locations[end_idx]["lon"] * 0.75
                    
                    fig.add_trace(go.Scattermapbox(
                        lat=[arrow_lat],
                        lon=[arrow_lon],
                        mode='text',
                        text=['➤'],
                        textfont=dict(size=16, color='green'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                
                # Add sequence numbers at each stop with better styling
                for idx, i in enumerate(result['path']):
                    # White circle background for number
                    fig.add_trace(go.Scattermapbox(
                        lat=[locations[i]["lat"]],
                        lon=[locations[i]["lon"]],
                        mode='markers',
                        marker=dict(size=20, color='white', opacity=0.9),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    
                    # Sequence number
                    fig.add_trace(go.Scattermapbox(
                        lat=[locations[i]["lat"]],
                        lon=[locations[i]["lon"]],
                        mode='text',
                        text=[str(idx)],
                        textfont=dict(size=12, color='black', family='Arial Black'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                
                fig.update_layout(
                    mapbox=dict(
                        style="open-street-map",
                        center=dict(lat=np.mean(lats), lon=np.mean(lons)),
                        zoom=4.5
                    ),
                    height=600,
                    margin=dict(l=0, r=0, t=30, b=0),
                    title={
                        'text': "🗺️ Optimal Delivery Route - India",
                        'x': 0.5,
                        'xanchor': 'center',
                        'font': {'size': 18, 'color': '#1f77b4'}
                    },
                    showlegend=True,
                    legend=dict(
                        yanchor="top",
                        y=0.99,
                        xanchor="left",
                        x=0.01,
                        bgcolor="rgba(255,255,255,0.8)"
                    )
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Route details with distances and costs
                st.subheader("📋 Detailed Route Information with Costs")
                
                route_data = []
                cumulative_dist = 0
                cumulative_cost = 0
                cumulative_time = 0
                
                for i in range(len(result['path'])):
                    stop_idx = result['path'][i]
                    
                    if i == 0:
                        segment_dist = 0
                        segment_cost = 0
                        segment_time = 0
                        eta = "START"
                    else:
                        prev_idx = result['path'][i-1]
                        segment_dist = dist_matrix[prev_idx][stop_idx]
                        cumulative_dist += segment_dist
                        
                        # Calculate segment costs
                        seg_fuel_cost = (segment_dist / fuel_efficiency) * fuel_price
                        seg_driver_cost = (segment_dist / avg_speed) * driver_cost
                        seg_toll_cost = (segment_dist / 100) * toll_cost_per_100km
                        seg_maintenance = segment_dist * maintenance_per_km
                        segment_cost = seg_fuel_cost + seg_driver_cost + seg_toll_cost + seg_maintenance
                        cumulative_cost += segment_cost
                        
                        # Calculate time
                        segment_time = (segment_dist / avg_speed) + (loading_unloading_time / 60)
                        cumulative_time += segment_time
                        
                        # ETA calculation
                        hours = int(cumulative_time)
                        minutes = int((cumulative_time - hours) * 60)
                        eta = f"{hours}h {minutes}m"
                    
                    route_data.append({
                        'Stop': i,
                        'City': locations[stop_idx]['name'],
                        'Segment (km)': f"{segment_dist:.1f}" if i > 0 else "START",
                        'Cumulative (km)': f"{cumulative_dist:.1f}",
                        'Segment Cost (₹)': f"₹{segment_cost:,.0f}" if i > 0 else "-",
                        'Cumulative Cost (₹)': f"₹{cumulative_cost:,.0f}",
                        'ETA': eta
                    })
                
                route_df = pd.DataFrame(route_data)
                st.dataframe(route_df, use_container_width=True, hide_index=True)
                
                # Distance matrix visualization
                with st.expander("🗺️ View Complete Distance Matrix"):
                    st.markdown("**Distance between all city pairs (in km):**")
                    
                    # Create distance matrix dataframe
                    city_names = [locations[i]['name'] for i in range(num_locations)]
                    dist_df = pd.DataFrame(dist_matrix, columns=city_names, index=city_names)
                    dist_df = dist_df.round(1)
                    
                    # Highlight the used route segments
                    st.dataframe(dist_df, use_container_width=True)
                    
                    # Heatmap of distances
                    fig_heatmap = px.imshow(
                        dist_matrix,
                        labels=dict(x="To City", y="From City", color="Distance (km)"),
                        x=city_names,
                        y=city_names,
                        color_continuous_scale='Viridis',
                        title="Distance Heatmap Between Cities"
                    )
                    fig_heatmap.update_layout(height=500)
                    st.plotly_chart(fig_heatmap, use_container_width=True)
                
                # Exploration history with better visualization
                if result['history']:
                    st.subheader("📈 Algorithm Optimization Progress")
                    
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        hist_df = pd.DataFrame(result['history'])
                        fig_hist = px.line(
                            hist_df, 
                            x='nodes_explored', 
                            y='best_cost',
                            title='Cost Reduction Over Time',
                            labels={'nodes_explored': 'Nodes Explored', 'best_cost': 'Best Cost (km)'},
                            markers=True
                        )
                        fig_hist.update_traces(line_color='#1f77b4', line_width=3)
                        fig_hist.add_hline(y=result['cost'], line_dash="dash", line_color="green",
                                          annotation_text="Final Optimal Solution")
                        st.plotly_chart(fig_hist, use_container_width=True)
                    
                    with col_b:
                        # Create comparison bar chart
                        if len(hist_df) > 1:
                            improvement_pct = ((hist_df['best_cost'].iloc[0] - result['cost']) / 
                                             hist_df['best_cost'].iloc[0] * 100)
                            
                            comparison_data = pd.DataFrame({
                                'Stage': ['Initial Bound', 'Final Optimal'],
                                'Distance (km)': [hist_df['best_cost'].iloc[0], result['cost']]
                            })
                            
                            fig_comp = px.bar(
                                comparison_data,
                                x='Stage',
                                y='Distance (km)',
                                title=f'Solution Improvement: {improvement_pct:.1f}% reduction',
                                color='Stage',
                                text='Distance (km)'
                            )
                            fig_comp.update_traces(texttemplate='%{text:.1f} km', textposition='outside')
                            st.plotly_chart(fig_comp, use_container_width=True)
                        
                        # Algorithm stats
                        st.metric("Total Improvements Found", len(hist_df))
                        st.metric("Search Space Pruned", 
                                 f"{((1 - result['nodes'] / math.factorial(num_locations-1)) * 100):.1f}%")
                
                # Shortest path highlighting
                st.subheader("🎯 Optimal Route Summary")
                
                avg_distance = result['cost'] / (len(result['path']) - 1)
                avg_cost_per_stop = costs['operating_cost'] / (len(result['path']) - 1)
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.success(f"""
                    **📍 Route:** {' → '.join([locations[i]['name'] for i in result['path']])}
                    
                    **🛣️ Total Distance:** {result['cost']:.2f} km  
                    **📊 Avg Segment:** {avg_distance:.2f} km  
                    **🚚 Vehicle:** {vehicle_type}
                    """)
                
                with summary_col2:
                    st.info(f"""
                    **💰 Total Cost:** ₹{costs['grand_total']:,.0f}  
                    **💵 Cost per km:** ₹{costs['cost_per_km']:.2f}  
                    **💸 Cost per stop:** ₹{avg_cost_per_stop:,.0f}  
                    **⏱️ Total Time:** {costs['total_time']:.1f} hours
                    """)
                
                # Cost efficiency metrics
                st.markdown("---")
                st.markdown("### 📈 Efficiency Metrics")
                eff_cols = st.columns(4)
                
                with eff_cols[0]:
                    st.metric("Revenue/Cost Ratio", f"{(costs['cargo_value'] / costs['grand_total']):.2f}x")
                with eff_cols[1]:
                    profit = costs['cargo_value'] * 0.1 - costs['grand_total']  # Assume 10% margin
                    st.metric("Estimated Profit", f"₹{profit:,.0f}", 
                             delta=f"{(profit/costs['grand_total']*100):.1f}%" if profit > 0 else None)
                with eff_cols[2]:
                    st.metric("Fuel Efficiency", f"{fuel_efficiency:.1f} km/L")
                with eff_cols[3]:
                    avg_speed_actual = result['cost'] / costs['travel_time']
                    st.metric("Actual Avg Speed", f"{avg_speed_actual:.1f} km/h")
                

# ==================== KNAPSACK TAB ====================
with tab2:
    st.header("0/1 Knapsack Problem - Cargo Loading Optimization")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("⚙️ Configuration")
        
        num_items = st.slider("Number of packages", 5, 15, 8)
        capacity = st.slider("Truck capacity (kg)", 50, 200, 100)
        
        if st.button("🔄 Generate New Problem", key="knapsack_gen"):
            st.session_state.knapsack_generated = True
    
    if 'knapsack_generated' not in st.session_state:
        st.session_state.knapsack_generated = True
    
    if st.session_state.knapsack_generated:
        np.random.seed(42)
        
        # Generate items
        items = []
        for i in range(num_items):
            weight = np.random.randint(5, 30)
            value = np.random.randint(10, 100)
            items.append({
                'id': i,
                'name': f"Package {i+1}",
                'weight': weight,
                'value': value,
                'ratio': value/weight
            })
        
        weights = [item['weight'] for item in items]
        values = [item['value'] for item in items]
        
        with col1:
            if st.button("🚀 Solve Knapsack", key="solve_knapsack"):
                with st.spinner("Solving with Branch & Bound..."):
                    start_time = time.time()
                    knapsack_solver = KnapsackBranchBound(weights, values, capacity)
                    best_items, best_profit = knapsack_solver.solve()
                    solve_time = time.time() - start_time
                    
                    st.session_state.knapsack_result = {
                        'items': best_items,
                        'profit': best_profit,
                        'time': solve_time,
                        'nodes': knapsack_solver.nodes_explored,
                        'history': knapsack_solver.exploration_history,
                        'weight': sum(weights[i] for i in best_items)
                    }
        
        with col2:
            if 'knapsack_result' in st.session_state:
                result = st.session_state.knapsack_result
                
                # Metrics
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Total Value", f"${result['profit']:.0f}")
                with metric_cols[1]:
                    st.metric("Total Weight", f"{result['weight']}/{capacity} kg")
                with metric_cols[2]:
                    st.metric("Solve Time", f"{result['time']:.3f}s")
                with metric_cols[3]:
                    st.metric("Nodes Explored", result['nodes'])
                
                # Visualization
                selected = [1 if i in result['items'] else 0 for i in range(num_items)]
                items_df = pd.DataFrame(items)
                items_df['Selected'] = selected
                items_df['Status'] = items_df['Selected'].map({1: '✅ Loaded', 0: '❌ Not Loaded'})
                
                # Bar chart
                fig = go.Figure()
                
                colors = ['green' if s == 1 else 'lightgray' for s in selected]
                
                fig.add_trace(go.Bar(
                    x=items_df['name'],
                    y=items_df['value'],
                    name='Value',
                    marker_color=colors,
                    text=items_df['Status'],
                    textposition='outside'
                ))
                
                fig.update_layout(
                    title='Package Selection (Green = Selected)',
                    xaxis_title='Package',
                    yaxis_title='Value ($)',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Scatter plot - Weight vs Value
                fig2 = px.scatter(items_df, x='weight', y='value', 
                                 color='Status', size='value',
                                 hover_data=['name', 'ratio'],
                                 title='Package Weight vs Value Analysis',
                                 labels={'weight': 'Weight (kg)', 'value': 'Value ($)'})
                st.plotly_chart(fig2, use_container_width=True)
                
                # Package details
                st.subheader("📦 Package Details")
                display_df = items_df[['name', 'weight', 'value', 'ratio', 'Status']].round(2)
                display_df.columns = ['Package', 'Weight (kg)', 'Value ($)', 'Value/Weight', 'Status']
                st.dataframe(display_df, use_container_width=True)
                
                # Capacity usage
                usage_pct = (result['weight'] / capacity) * 100
                st.progress(usage_pct / 100)
                st.caption(f"Capacity Usage: {usage_pct:.1f}%")
                
                # Exploration history
                if result['history']:
                    st.subheader("📈 Algorithm Progress")
                    hist_df = pd.DataFrame(result['history'])
                    fig_hist = px.line(hist_df, x='nodes_explored', y='best_profit',
                                      title='Best Profit vs Nodes Explored',
                                      labels={'nodes_explored': 'Nodes Explored', 
                                             'best_profit': 'Best Profit ($)'})
                    st.plotly_chart(fig_hist, use_container_width=True)

# ==================== COMPARISON TAB ====================
with tab3:
    st.header("Algorithm Performance Comparison")
    
    if 'tsp_result' in st.session_state and 'knapsack_result' in st.session_state:
        tsp = st.session_state.tsp_result
        knap = st.session_state.knapsack_result
        
        # Comparison metrics
        comp_data = {
            'Algorithm': ['TSP (Branch & Bound)', 'Knapsack (Branch & Bound)'],
            'Solve Time (s)': [tsp['time'], knap['time']],
            'Nodes Explored': [tsp['nodes'], knap['nodes']],
            'Solution Quality': ['Optimal', 'Optimal']
        }
        
        comp_df = pd.DataFrame(comp_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(comp_df, x='Algorithm', y='Solve Time (s)',
                        title='Execution Time Comparison',
                        color='Algorithm')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(comp_df, x='Algorithm', y='Nodes Explored',
                        title='Nodes Explored Comparison',
                        color='Algorithm')
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("📊 Detailed Comparison")
        st.dataframe(comp_df, use_container_width=True)
        
        # Algorithm complexity analysis
        st.subheader("🔬 Algorithm Complexity Analysis")
        
        complexity_data = {
            'Algorithm': ['TSP Branch & Bound', 'Knapsack Branch & Bound'],
            'Time Complexity (Worst)': ['O(n!)', 'O(2^n)'],
            'Time Complexity (Average)': ['Better than O(n!)', 'Better than O(2^n)'],
            'Space Complexity': ['O(n)', 'O(n)'],
            'Optimality': ['Guaranteed', 'Guaranteed']
        }
        
        complexity_df = pd.DataFrame(complexity_data)
        st.dataframe(complexity_df, use_container_width=True)
        
    else:
        st.info("👈 Please solve both problems to see the comparison!")
        st.markdown("""
        ### About Branch & Bound
        
        **Branch and Bound** is an algorithm design paradigm for discrete and combinatorial optimization problems.
        
        #### Key Concepts:
        1. **Branching**: Divide the problem into smaller subproblems
        2. **Bounding**: Calculate bounds to prune subproblems that cannot lead to optimal solutions
        3. **Pruning**: Discard subproblems with bounds worse than current best solution
        
        #### Advantages:
        - ✅ Guarantees optimal solution
        - ✅ Often faster than brute force
        - ✅ Can find good solutions early
        
        #### Applications:
        - 🚚 Logistics and routing
        - 📦 Resource allocation
        - 🏭 Production scheduling
        - 🎯 Portfolio optimization
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🚀 Branch & Bound Logistics Optimizer | Built with Streamlit & Plotly</p>
</div>
""", unsafe_allow_html=True)