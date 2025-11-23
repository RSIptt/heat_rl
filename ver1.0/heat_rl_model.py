"""
rl_temperature_control.py

說明：
這是一個完整的範例 Python 檔案，用於建立一個隔水加溫的模擬環境並用SAC訓練一個控制器。
- 主溶液 (sample)：1000 g 水
- 中間介質 (medium)：100 g 水（直接被加熱）
- 環境溫度 (env_temp)
- 加熱器只能把熱功率加到中間介質

動力學近似：
- 解（sample）升溫：(Q_transfer - Q_loss) * dt = M_sample * c * dT_sample
  其中 Q_transfer = K_conv * (T_medium - T_sample) （由介質傳給溶液）
        Q_loss = K_env * (T_sample - T_env) （溶液對外界散熱）
- 中間介質升溫： (P_heater - Q_transfer) * dt = M_medium * c * dT_medium

獎勵（reward）設計：
- 目標溫度 target_T
- 若 |T_sample - target_T| <= 0.1 -> 視為穩定（給穩定獎勵與時間獎勵）
- 若 |T_sample - target_T| <= 0.2 -> 給予按比例獎勵  (1 - |err|/0.2)
- 若 T_sample > target_T + 0.2 -> 超溫懲罰 (負值)
- 額外懲罰：功率使用（鼓勵節能） & 介質溫度急變懲罰（可選）
- 越快進入穩定區（持續時間越短）給越高回報：我們在成功達穩定時加一個 time_bonus = max(0, (max_steps - step)/max_steps)

動作空間 (action)：
- agent 的輸出是 -1..1 的連續值，代表對"當前功率百分比"的變化率。
- 我們把功率表示為百分比 p → 實際功率 P = p * P_max
- 這樣 agent 決定要增加或減少功率（符合要求：模型判斷增加或減少功率）

訓練：
- 使用 stable-baselines3 的 SAC

注意：
- 若沒有安裝 stable-baselines3 / gym / torch，請先 pip install
    pip install stable-baselines3[extra] gym==0.21.0
  （或使用相容的版本）

使用：
- 直接執行此檔案會建立環境並開始訓練（如安裝好依賴）。
- 也可以 import 裡面的 ThermalEnv 在你自己的腳本或 RL 平台中使用。

"""

"""
rl_temperature_control_gymnasium.py

更新內容：
- 改用 gymnasium 取代舊的 gym（Gym 已停止維護）
- step() 改為回傳 obs, reward, terminated, truncated, info
- reset() 改為回傳 obs, info
- Stable-Baselines3 (SB3) 完整支援 gymnasium
- 動作 / 環境邏輯保持相同

"""

import math
import numpy as np
import os
import gymnasium as gym
from gymnasium import spaces
import torch
torch.set_num_threads(8)

# --------- 環境定義 ----------
class GeneralThermalEnv(gym.Env):
    """
    泛化版溫控環境
    特點：
    1. Reset 時隨機生成目標溫度 (35~90度)。
    2. Observation 加入 'T_sample' (絕對溫度)，讓 Agent 學習散熱與溫度的關係。
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 min_target=40.0,
                 max_target=120.0,
                 target_temp=60,
                 env_temp=25.0,
                 max_steps=400,
                 render_mode=None):
        
        self.min_target = min_target
        self.max_target = max_target
        self.env_temp = float(env_temp)
        
        # 物理參數
        self.mass_sample = 1000.0
        self.mass_medium = 100.0
        self.c = 4.186
        self.P_max = 4000.0
        self.K_conv = 100.0
        self.K_env = 30.0
        self.K_env_max=30.0
        self.K_env_min=5.0
        self.dt = 1.0
        self.max_steps = max_steps
        self.power_change_limit = 0.1 
        self.render_mode = render_mode

        # --- 修改 1: 預先建立目標溫度列表 (矩陣/陣列) ---
        # 建立從 min 到 max，步長為 2.0 的陣列，例如 [40, 42, 44, ... 120]
        # 使用 arange 時 max 不包含在內，所以加一個小數值確保包含 max_target
        self.possible_targets = np.arange(min_target, max_target + 0.1, 2.0)
        

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation Space
        # [誤差, delta_p,介質溫差, 溫升速率, 絕對溫度, 環境散熱係數]
        # 範圍設定寬鬆一點以容納各種極端情況
        high = np.array([100.0, 0.1,200.0, 10.0, 200.0, self.K_env_max], dtype=np.float32)
        low = np.array([-100.0, -0.1,-200.0,  -10.0, -50.0, self.K_env_min], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.np_random = np.random.default_rng()
        self.target_temp = target_temp

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # --- 修改 2: 從預設矩陣中隨機挑選目標溫度 ---
        self.target_temp = float(self.np_random.choice(self.possible_targets))

        # --- 修改 3: 初始溫度為目標溫度隨機加減 20 度 ---
        # 產生一個 -20 到 +20 之間的隨機偏差
        temp_deviation = self.np_random.uniform(-20.0, 20.0)
        self.T_sample = self.target_temp + temp_deviation

        self.K_env = self.np_random.uniform(self.K_env_min, self.K_env_max)
        print(f"K_env:{self.K_env}")
        # 假設初始時，介質溫度與樣品溫度達到平衡 (或是也給一點隨機)
        # 這裡設為相同，讓模型單純處理樣品溫度的偏差
        self.T_medium = self.T_sample
        
        self.power_percent = 0.0
        self.delta_p = 0.0
        self.step_count = 0
        self.stable_counter = 0
        self.prev_T_sample = self.T_sample

        # 確保初始觀測值正確計算
        return self._get_obs(), {}

    def _get_obs(self):
        error = self.target_temp - self.T_sample
        medium_diff = self.T_medium - self.T_sample
        dt_sample = self.T_sample - self.prev_T_sample
        #dt_env =  self.T_sample - self.env_temp
        # --- 關鍵修改 2: 加入絕對溫度資訊 ---
        # 讓神經網路知道：現在是 80度 (散熱快) 還是 40度 (散熱慢)
        # 也可以選擇 normalize: (self.T_sample - 25) / 100.0
        obs = np.array([error, self.delta_p, medium_diff, dt_sample, self.T_sample, self.K_env], dtype=np.float32)
        return obs

    def step(self, action):
        act = np.clip(action[0], -1.0, 1.0)
        delta_p = act * self.power_change_limit
        self.delta_p = delta_p
        self.power_percent = np.clip(self.power_percent + delta_p, 0.0, 1.0)

        
        # 物理計算
        P_heater = self.power_percent * self.P_max
        Q_transfer = self.K_conv * (self.T_medium - self.T_sample)
        Q_loss = self.K_env * (self.T_sample - self.env_temp)

        dT_medium = (P_heater - Q_transfer) * self.dt / (self.mass_medium * self.c)
        dT_sample = (Q_transfer - Q_loss) * self.dt / (self.mass_sample * self.c)

        self.prev_T_sample = self.T_sample
        self.T_medium += dT_medium
        self.T_sample += dT_sample
        self.step_count += 1

        # Reward 設計 (保持之前優化過的)
        error = self.target_temp - self.T_sample
        abs_error = abs(error)
        
        # --- 修改 6: Potential-based Shaping Reward ---
        # 獎勵任何向目標靠近的行為
        prev_error = abs(self.target_temp - self.prev_T_sample)
        reward = 0.0
        # 如果誤差變小 (prev > curr)，這項為正；反之為負
        # 係數給大一點，讓它成為主要的引導訊號
        reward += 10.0 * (prev_error - abs_error)

        reward -= 0.1 * abs_error # 距離懲罰


        if abs_error < 0.5:
            # --- 修改 7: 加大梯度 ---
            # 原本是 5.0，現在改為 10.0，讓靠近 0 的誘因更強
            reward += 1.0 + (0.5 - abs_error) * 10.0
            
            if abs_error < 0.1:
                reward += 4.0
                self.stable_counter += 1
            else:
                self.stable_counter = 0
                #if abs(delta_p) < 0.005: reward -= 2.0
        else:
            self.stable_counter = 0
            
        # 節能獎勵
        if abs_error < 1.0:
            reward -= 0.05 * self.power_percent

        #reward -= 0.1 * abs(act) # 平滑動作

        terminated = False
        # 因為目標隨機，有些高溫目標很難達到，這裡放寬成功標準
        if self.stable_counter >= 20: 
            print(f"長時間穩定，T_sample:{self.T_sample}|target_temp:{self.target_temp}")
            reward += 100+4.0*(self.max_steps-self.step_count)
            terminated = True

        # 超溫懲罰 (相對於目標)
        if self.T_sample > self.target_temp + 2.0:
            reward -= 5.0

        truncated = (self.step_count >= self.max_steps)
        
        info = {
            "T_sample": self.T_sample,
            "target": self.target_temp,
            "error": abs_error
        }

        return self._get_obs(), reward, terminated, truncated, info

def plot_thermal_control_results(history, title="RL 溫控結果分析"):
    """
    將溫控模擬結果繪製成雙子圖。

    Args:
        history (dict): 包含 'step', 'T_sample', 'T_medium', 'target', 'power' 的字典。
        title (str): 圖表的總標題。
    """
    import matplotlib.pyplot as plt
    import platform
    if not history["step"]:
        print("錯誤：歷史數據為空，無法繪圖。")
        return

    # --- 1. 設置中文字型 (確保標籤正常顯示) ---
    sys_str = platform.system()
    if sys_str == "Windows":
        plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei'] 
    elif sys_str == "Darwin": # macOS
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
    else:
        # Linux 或其他系統常見字型
        plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei'] 
    plt.rcParams['axes.unicode_minus'] = False # 解決負號顯示問題

    # --- 2. 繪圖設定 ---
    steps = history["step"]
    
    # 建立雙子圖，共用 X 軸
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(title, fontsize=16)

    # --- 子圖 1: 溫度曲線 ---
    ax1.plot(steps, history["target"], 'g--', label='目標溫度 (Target)', linewidth=2, alpha=0.7)
    ax1.plot(steps, history["T_medium"], 'r-', label='介質溫度 (Medium)', linewidth=1, alpha=0.5)
    ax1.plot(steps, history["T_sample"], 'b-', label='樣本溫度 (Sample)', linewidth=2)
    
    ax1.set_title('溫度監測')
    ax1.set_ylabel('溫度 (°C)')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # 標註最終誤差
    T_sample_final = history["T_sample"][-1]
    target_final = history["target"][-1]
    final_err = T_sample_final - target_final
    ax1.text(steps[-1]*0.7, target_final + 5, 
             f"最終誤差: {final_err:.3f}°C", 
             fontsize=12, color='blue', verticalalignment='bottom')

    # --- 子圖 2: 功率曲線 ---
    ax2.plot(steps, history["power"], 'k-', label='功率輸出 (Power %)', linewidth=1)
    ax2.fill_between(steps, history["power"], color='gray', alpha=0.2)
    
    ax2.set_title('加熱器功率輸出')
    ax2.set_ylabel('功率 (%)')
    ax2.set_xlabel('時間步 (Steps)')
    ax2.set_ylim(-5, 105)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # 調整佈局以容納 suptitle
    plt.show()

# ----------------- 訓練示範（使用 Gymnasium + Stable-Baselines3） -----------------
if __name__ == '__main__':
    
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor

    def make_env():
        return Monitor(GeneralThermalEnv(target_temp=60.0, env_temp=25.0))

    env = DummyVecEnv([make_env])
    model_name = "sac_thermal_controller_gymnasium_general"
    if True:
        model = SAC.load(model_name,env=env)
    else:
        # 訓練建議參數
        model = SAC(
            "MlpPolicy",
            env=env,
            verbose=1,
            learning_rate=1e-3,    # 可以稍微調大一點，因為環境變簡單了
            batch_size=512,        # 較大的 Batch size 有助於穩定梯度
            buffer_size=50000,
            ent_coef="auto",       # 自動調整探索率
        )

        TIMESTEPS = 60_000
        model.learn(total_timesteps=TIMESTEPS, log_interval=10)

    model.save(model_name)

    # Test
    test_env = GeneralThermalEnv(target_temp=60.0, env_temp=25.0)
    obs, info = test_env.reset()
    # 準備儲存數據的容器
    history = {
        "step": [],
        "T_sample": [],
        "T_medium": [],
        "target": [],
        "power": []
    }
    # 執行測試迴圈
    steps_to_run = 300
    for i in range(steps_to_run):
        # 預測動作 (使用訓練好的模型)
        action, _ = model.predict(obs, deterministic=True)
        
        # 執行一步
        obs, reward, terminated, truncated, info = test_env.step(action)
        
        # --- 記錄數據 ---
        history["step"].append(i)
        history["T_sample"].append(test_env.T_sample)
        history["T_medium"].append(test_env.T_medium)
        history["target"].append(test_env.target_temp)
        history["power"].append(test_env.power_percent * 100) # 轉成百分比
        if terminated: break
        #if i % 100 == 0:
        #    print(f"Step {i}: T_sample={test_env.T_sample:.2f}, Power={test_env.power_percent*100:.1f}%")
    print(f"K_env:{test_env.K_env}")
        
    # --- 呼叫繪圖函數 ---
    plot_thermal_control_results(
        history, 
        title=f"SAC 控制器 @ Target {test_env.target_temp}°C"
    )
        #if terminated or truncated:
            #break

    

    print("程式結束")
