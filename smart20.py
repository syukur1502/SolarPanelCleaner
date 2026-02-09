import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque
import random
import google.generativeai as genai
import os
import time

# ==========================================
# 1. KONFIGURASI
# ==========================================
GRID_SIZE = 10  
BATTERY_MAX = 100
RECHARGE_RATE = 10.0       

# Ekonomi
POWER_PRICE_PER_KWH = 0.15      # Harga listrik
PANEL_OUTPUT_PER_TICK = 0.5     # Produksi listrik per detik jika bersih

# Warna
COLOR_BG = '#0f172a'; COLOR_GRID_LINES = '#334155' 
COLOR_ROBOT = '#06b6d4'; COLOR_DIRT = '#fbbf24'      
COLOR_CHARGER = '#22c55e'; COLOR_PATH = '#ef4444'
COLOR_STATIC_OBS = '#64748b'; COLOR_DYNAMIC_OBS = '#d946ef' 

# Kode Objek
EMPTY = 0; DIRT = 1; CHARGER = 2; STATIC_OBS = 3; DYNAMIC_OBS = 4

# ==========================================
# 2. LOGIC
# ==========================================
def init_gemini():
    api_key = None
    if "GEMINI_API_KEY" in st.secrets: api_key = st.secrets["GEMINI_API_KEY"]
    elif "GEMINI_API_KEY" in os.environ: api_key = os.environ["GEMINI_API_KEY"]
    if api_key:
        try:
            genai.configure(api_key=api_key)
            return True
        except: return False
    return False

def get_ai_analysis(robot_state, grid_stats):
    try:
        model = genai.GenerativeModel('gemini-2.0-flash')
        prompt = f"System: Solar Robot. Battery {robot_state}%. Dirt {grid_stats}%. Action (Max 3 words):"
        response = model.generate_content(prompt)
        return response.text.strip()
    except: return "Calculating..."

def bfs_shortest_path(grid, start, goal):
    rows, cols = grid.shape
    queue = deque([[start]]); visited = set([start])
    while queue:
        path = queue.popleft(); r, c = path[-1]
        if (r, c) == goal: return path[1:] 
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if grid[nr, nc] not in [STATIC_OBS, DYNAMIC_OBS] and (nr, nc) not in visited:
                    visited.add((nr, nc)); new_path = list(path); new_path.append((nr, nc)); queue.append(new_path)
    return None 

def find_nearest_dirt(grid, start):
    rows, cols = grid.shape; dirt_locs = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == DIRT:
                dist = abs(start[0] - r) + abs(start[1] - c); dirt_locs.append(((r, c), dist))
    if not dirt_locs: return None
    dirt_locs.sort(key=lambda x: x[1]); return dirt_locs[0][0]

def update_environment(grid, weather_trigger=None):
    rows, cols = grid.shape; new_grid = grid.copy()
    
    if weather_trigger == "STORM":
        for _ in range(15): 
            r,c = random.randint(0,9), random.randint(0,9)
            if new_grid[r,c] == EMPTY: new_grid[r,c] = DIRT
    elif weather_trigger == "RAIN":
        for r in range(rows):
            for c in range(cols):
                if new_grid[r, c] == DIRT and random.random() < 0.7: new_grid[r, c] = EMPTY
    elif random.random() < 0.2: 
        r,c = random.randint(0,9), random.randint(0,9)
        if new_grid[r,c] == EMPTY: new_grid[r,c] = DIRT
    
    obs_list = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == DYNAMIC_OBS: obs_list.append((r, c)); new_grid[r, c] = EMPTY 
    
    for r, c in obs_list:
        moves = [(-1,0), (1,0), (0,-1), (0,1), (0,0)]
        dr, dc = random.choice(moves); nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            if new_grid[nr, nc] in [EMPTY, DIRT]: new_grid[nr, nc] = DYNAMIC_OBS
            else: new_grid[r, c] = DYNAMIC_OBS 
        else: new_grid[r, c] = DYNAMIC_OBS
        
    return new_grid

class SmartRobot:
    def __init__(self):
        self.pos = (0,0); self.battery = 100; self.path = []; self.status = "Ready"
        self.ai_msg = "Connecting..."
    
    def move(self, grid):
        if self.battery <= 0: self.status = "DEAD"; return
        if self.pos == (0,0) and self.battery < 100:
            self.battery = min(100, self.battery + RECHARGE_RATE)
            self.status = "CHARGING"; return
        
        target = find_nearest_dirt(grid, self.pos)
        if self.battery < 25: target = (0,0); self.status = "LOW BATT"
        
        if target:
            path = bfs_shortest_path(grid, self.pos, target)
            if path:
                self.path = path
                self.pos = path[0] 
                self.battery -= 1.0
                if grid[self.pos] == DIRT:
                    grid[self.pos] = EMPTY; self.status = "CLEANING"
                else: self.status = "MOVING"
            else:
                self.status = "BLOCKED (Rerouting)"
                self.path = []
                valid_moves = []
                r, c = self.pos
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr,nc] not in [STATIC_OBS, DYNAMIC_OBS]:
                        valid_moves.append((nr, nc))
                if valid_moves: self.pos = random.choice(valid_moves)
        else: self.status = "IDLE"; self.pos = (0,0)

# ==========================================
# 3. SETUP
# ==========================================
st.set_page_config(page_title="Solar Cleaner 10x10", layout="wide", page_icon="☀️")

if 'sim_map' not in st.session_state:
    st.session_state.sim_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for _ in range(15): st.session_state.sim_map[random.randint(0,9), random.randint(0,9)] = DIRT
    for _ in range(5): st.session_state.sim_map[random.randint(1,9), random.randint(1,9)] = STATIC_OBS
    for _ in range(3): st.session_state.sim_map[random.randint(1,9), random.randint(1,9)] = DYNAMIC_OBS
    st.session_state.sim_map[0,0] = CHARGER
    
    st.session_state.bot = SmartRobot()
    st.session_state.run = False
    st.session_state.total_energy = 0.0 # INIT TOTAL ENERGY
    st.session_state.weather_trigger = None
    st.session_state.gemini_active = init_gemini()
    st.session_state.last_ai = 0

# ==========================================
# 4. DASHBOARD UI
# ==========================================
st.title("☀️ Solar Panel Cleaner (10x10)")
st.markdown("---")

outer_left, outer_right = st.columns([1, 3.5])

with outer_left:
    st.subheader("🎮 Controls")
    label = "⏸️ PAUSE" if st.session_state.run else "▶️ START"
    if st.button(label, type="primary", use_container_width=True):
        st.session_state.run = not st.session_state.run
        st.rerun()

    c1, c2 = st.columns(2)
    if c1.button("🌪️ STORM", use_container_width=True): 
        st.session_state.weather_trigger = "STORM"
        st.rerun() 
    if c2.button("🌧️ RAIN", use_container_width=True): 
        st.session_state.weather_trigger = "RAIN"
        st.rerun()
    
    st.divider()
    st.info("Legend:\n\n🔵 Robot | 🟡 Dirt\n\n🟩 Charger | ✖️ Wall\n\n🔺 Obstacle")

# ==========================================
# 5. FRAGMENT UTAMA
# ==========================================
@st.fragment(run_every=1.0) 
def render_live():
    current_weather = st.session_state.weather_trigger

    # UPDATE LOGIC
    if st.session_state.run or current_weather:
        st.session_state.sim_map = update_environment(st.session_state.sim_map, current_weather)
        if current_weather: st.session_state.weather_trigger = None
        
        if st.session_state.run:
            st.session_state.bot.move(st.session_state.sim_map)
            
            # --- HITUNG DUIT (REVENUE) ---
            dirt_cnt = np.count_nonzero(st.session_state.sim_map == DIRT)
            eff = max(0, 100 - dirt_cnt)
            # Jika efisiensi 90%, tambah 0.45 energy. Jika 50%, tambah 0.25.
            produced = (eff / 100) * PANEL_OUTPUT_PER_TICK 
            st.session_state.total_energy += produced
            
            # AI Update
            if time.time() - st.session_state.last_ai > 5:
                try: st.session_state.bot.ai_msg = get_ai_analysis(st.session_state.bot.battery, eff)
                except: pass
                st.session_state.last_ai = time.time()

    # RENDERING
    c_map, c_stats = st.columns([2.5, 1])
    
    with c_map:
        fig, ax = plt.subplots(figsize=(6,6), facecolor=COLOR_BG)
        ax.set_facecolor(COLOR_BG)
        
        ax.set_xticks(np.arange(-.5, 10, 1)); ax.set_yticks(np.arange(-.5, 10, 1))
        ax.grid(color=COLOR_GRID_LINES, linewidth=1, linestyle='-') 
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        
        grid = st.session_state.sim_map
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if grid[r,c] == DIRT: ax.add_patch(patches.Circle((c,r), 0.2, color=COLOR_DIRT))
                elif grid[r,c] == CHARGER: 
                    ax.add_patch(patches.Rectangle((c-.4,r-.4), 0.8,0.8, fill=False, edgecolor=COLOR_CHARGER, linewidth=2))
                    ax.text(c, r, "H", color=COLOR_CHARGER, ha='center', va='center', fontweight='bold', fontsize=8)
                elif grid[r,c] == STATIC_OBS: 
                    ax.plot([c-0.3,c+0.3],[r-0.3,r+0.3], color=COLOR_STATIC_OBS, linewidth=2)
                    ax.plot([c-0.3,c+0.3],[r+0.3,r-0.3], color=COLOR_STATIC_OBS, linewidth=2)
                elif grid[r,c] == DYNAMIC_OBS: 
                    ax.add_patch(patches.Polygon([[c,r+.3],[c-.3,r-.3],[c+.3,r-.3]], color=COLOR_DYNAMIC_OBS))
        
        if st.session_state.bot.path:
            py = [p[0] for p in st.session_state.bot.path]; px = [p[1] for p in st.session_state.bot.path]
            py.insert(0, st.session_state.bot.pos[0]); px.insert(0, st.session_state.bot.pos[1])
            ax.plot(px, py, color=COLOR_PATH, alpha=0.6, linewidth=2)
            
        rr, rc = st.session_state.bot.pos
        ax.add_patch(patches.Circle((rc, rr), 0.35, color=COLOR_ROBOT, zorder=10))

        # Visual Weather
        if current_weather == "RAIN":
            for _ in range(70): 
                rx = random.uniform(-0.5, 9.5); ry = random.uniform(-0.5, 9.5)
                ax.plot([rx, rx], [ry, ry+0.6], color='#3b82f6', linewidth=2, alpha=0.9, zorder=30)
            ax.text(4.5, 5, "HEAVY RAIN", color="#3b82f6", fontsize=20, fontweight='bold', ha='center', zorder=31, alpha=0.8)
        elif current_weather == "STORM":
            ax.add_patch(patches.Rectangle((-0.5, -0.5), 10, 10, color='#eab308', alpha=0.3, zorder=25))
            ax.text(4.5, 5, "SANDSTORM", color="#facc15", fontsize=20, fontweight='bold', ha='center', zorder=31, alpha=0.9)

        ax.set_xlim(-0.5, 9.5); ax.set_ylim(9.5, -0.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c_stats:
        st.subheader("🧠 AI Copilot")
        st.info(st.session_state.bot.ai_msg) 
        st.divider()
        st.subheader("📊 Metrics")
        
        dirt_cnt = np.count_nonzero(st.session_state.sim_map == DIRT)
        eff = max(0, 100 - dirt_cnt)
        
        # Hitung Revenue Total
        revenue = st.session_state.total_energy * POWER_PRICE_PER_KWH
        
        st.metric("Grid Efficiency", f"{eff}%")
        st.metric("Revenue (USD)", f"${revenue:.2f}") # <--- INI SUDAH KEMBALI
        st.metric("Battery Level", f"{int(st.session_state.bot.battery)}%")
        st.progress(int(st.session_state.bot.battery))
        
        status_display = st.session_state.bot.status
        if current_weather == "RAIN": status_display = "🌧️ RAIN (Auto-Cleaning)"
        if current_weather == "STORM": status_display = "🌪️ STORM (Dirt Accumulating)"
        st.caption(f"Status: {status_display}")

with outer_right:
    render_live()