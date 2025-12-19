import numpy as np
import matplotlib.pyplot as plt

# 1. Исходные данные
l_over_lambda = 0.45  # l/λ = 0.45 (так как 2l/λ = 0.9)
kl = 2 * np.pi * l_over_lambda

# массив углов theta от 0 до pi
# добавил малый отступ (1e-5), чтобы избежать деления на ноль в точках 0 и 180
theta = np.linspace(1e-5, np.pi - 1e-5, 2000)

# 2. Аналитический расчет
# расчет характеристики направленности F(theta)
def calculate_F(theta_arr):
    num = np.cos(kl * np.cos(theta_arr)) - np.cos(kl)
    den = np.sin(theta_arr)
    return np.abs(num / den)

f_vals = calculate_F(theta)

# Нормировка
F = f_vals / np.max(f_vals)

# Расчет D_max
integral_val = np.trapezoid((F**2) * np.sin(theta), theta)
D_max = 2.0 / integral_val
D_max_dB = 10 * np.log10(D_max)

print(f"--- Результаты расчета ---")
print(f"D_max (аналитика, разы): {D_max:.4f}")
print(f"D_max (аналитика, дБ):   {D_max_dB:.3f} dB")

# Зависимость КНД от угла
D_theta = (F**2) * D_max
D_theta_dB = 10 * np.log10(np.maximum(D_theta, 1e-12))  # Защита от log(0)

# 3. Загрузка данных CST
sim_txt_path = "farfield.txt"

# skiprows=2 пропускает заголовок
# Если данные начинаются не с 3-й строки, измени skiprows
data = np.loadtxt(sim_txt_path, skiprows=2)
    
# Колонка 0: Theta [deg.]
# Колонка 1: Phi [deg.]  -- нужна эта колонка для фильтрации
# Колонка 2: Abs(Dir.)
    
all_theta = data[:, 0]
all_phi   = data[:, 1]
all_gain  = data[:, 2]
    
# ФИЛЬТРАЦИЯ
# Берем только те строки, где Phi == 0 (или очень близко к 0)
# Это уберет лишние линии от других сечений
mask = (np.abs(all_phi - 0.0) < 0.001) 
    
theta_sim_deg = all_theta[mask]
D_sim = all_gain[mask]
    
# Перевод данных CST
theta_sim_rad = np.deg2rad(theta_sim_deg)
D_sim_dB = 10 * np.log10(np.maximum(D_sim, 1e-12))

# 4. Визуализация
theta_deg = np.rad2deg(theta)

# --- График 1: Декартовая, Линейный масштаб ---
plt.figure(figsize=(8, 5))
plt.plot(theta_deg, D_theta, label="Аналитика", lw=2)
plt.plot(theta_sim_deg, D_sim, label="CST", lw=2, ls="--")
plt.xlabel(r"$\theta$ (градусы)")
plt.ylabel("D(θ), разы")
plt.title("1. КНД в декартовых координатах (разы)")
plt.grid(True, alpha=0.3)
plt.xlim(0, 180)
plt.legend()
plt.tight_layout()

# --- График 2: Декартовая, Логарифмический масштаб (дБ) ---
plt.figure(figsize=(8, 5))
plt.plot(theta_deg, D_theta_dB, label="Аналитика", lw=2)
plt.plot(theta_sim_deg, D_sim_dB, label="CST", lw=2, ls="--")
plt.xlabel(r"$\theta$ (градусы)")
plt.ylabel("D(θ), дБ")
plt.title("2. КНД в декартовых координатах (дБ)")
plt.grid(True, alpha=0.3)
plt.xlim(0, 180)
plt.ylim(bottom=-120) # Обрезаем нижний шум для чистоты графика
plt.legend()
plt.tight_layout()

# --- График 3: Полярная, Линейный масштаб ---
plt.figure(figsize=(6, 6))
ax1 = plt.subplot(111, projection="polar")
ax1.plot(theta, D_theta, label="Аналитика", lw=2)
ax1.plot(theta_sim_rad, D_sim, label="CST", lw=2, ls="--")
ax1.set_title("3. Полярная диаграмма (разы)", va="bottom")
ax1.set_theta_zero_location("N") # 0 градусов сверху (опционально)
ax1.set_theta_direction(-1)      # По часовой стрелке (опционально)
ax1.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
ax1.grid(True, alpha=0.3)

# --- График 4: Полярная, Логарифмический масштаб (дБ) ---
plt.figure(figsize=(6, 6))
ax2 = plt.subplot(111, projection="polar")
ax2.plot(theta, D_theta_dB, label="Аналитика", lw=2)
ax2.plot(theta_sim_rad, D_sim_dB, label="CST", lw=2, ls="--")
ax2.set_title("4. Полярная диаграмма (дБ)", va="bottom")
ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
ax2.set_rlim(bottom=-30) # Центр круга соответствует -30 дБ
ax2.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
ax2.grid(True, alpha=0.3)

plt.show()