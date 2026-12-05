# -*- coding: utf-8 -*-
"""
手机流量估计：MLP 回归（简洁版）
输入：用什么 App、每天用多久、网课多久、是否连 WiFi
输出：今天消耗的蜂窝流量（MB）—— 连续数值，回归任务
运行：pip install numpy scikit-learn matplotlib
      python traffic_mlp.py
"""

# 1. 导入
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# 我们故意每轮只训练 1 次并手动循环，sklearn 的"未收敛"提示属正常现象
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# 让图表里的中文正常显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 2. 超参数（想调效果就改这里）
SEED = 42                       # 随机种子
HIDDEN = (32,)                  # 隐藏层结构：1 层 32 个神经元
EPOCHS = 800                    # 训练轮数
TEST_SIZE = 0.2                 # 测试集占比

# 3. 造示例数据（换成真实数据时见文件末尾说明）
APP_RATE = np.array([30, 180, 150, 220, 100])   # 微信/抖音/B站/网课App/游戏 每小时 MB

def make_data(n=500):
    rng = np.random.default_rng(SEED)
    app = rng.integers(0, 5, n)                 # 0~4 五种 App
    hours = rng.uniform(0.5, 12, n)             # 使用时长（小时）
    course = rng.uniform(0, 6, n)               # 网课时长（小时）
    wifi = rng.binomial(1, 0.5, n)              # 是否连 WiFi
    traffic = APP_RATE[app] * hours + 100 * course + 25 * course * hours / 12
    traffic = traffic * np.where(wifi == 1, 0.28, 1) + rng.normal(0, 18, n)
    traffic = np.clip(traffic, 5, None)
    X = np.column_stack([app, hours, course, wifi])
    return X, traffic

X, y = make_data()

# 4. 划分 + 标准化（必须先划分，再只在训练集上 fit）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 标签也标准化：流量数值在 0~3000 之间，不标准化会让训练很难收敛
y_mean, y_std = y_train.mean(), y_train.std()
y_train_s = (y_train - y_mean) / y_std

# 5. 搭建 MLP 并训练（max_iter=1 + warm_start 用来逐轮记录损失）
model = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam",
                     alpha=1e-4, learning_rate_init=0.003, max_iter=1,
                     warm_start=True, tol=0.0, random_state=SEED)
losses = []
for epoch in range(EPOCHS):
    model.fit(X_train_s, y_train_s)
    losses.append(model.loss_ * y_std ** 2)   # 换算回 MB²

# 6. 评估：MSE / RMSE（预测值要还原成 MB）
y_pred = np.maximum(0, model.predict(X_test_s) * y_std + y_mean)   # 流量不能为负
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f"测试 MSE  = {mse:.1f} MB²")
print(f"测试 RMSE = {rmse:.1f} MB")

# 7. 新样本预测：[App编号, 使用时长, 网课时长, 是否WiFi]
samples = np.array([[1, 5.0, 1.0, 0],    # 抖音 5 小时 + 1 小时网课 + 不连 WiFi
                    [0, 2.0, 0.0, 1]])   # 微信 2 小时 + 连 WiFi
print("预测流量(MB):", np.round(np.maximum(0, model.predict(scaler.transform(samples)) * y_std + y_mean), 1))

# 8. 画损失下降图
plt.plot(losses, color="#0d9488")
plt.title("训练损失下降")
plt.xlabel("训练轮数")
plt.ylabel("MSE")
plt.grid(alpha=.3)
plt.tight_layout()
plt.savefig("assets/img/traffic_loss.png", dpi=150)
print("图片已保存到 assets/img/traffic_loss.png")

# ============================================================
# 换成真实采集的数据：
# 把上面的 X, y = make_data() 改成下面这行，CSV 表头顺序为：
# App编号,使用时长,网课时长,是否WiFi,当日流量MB
# X, y = load_real_data("你的数据.csv")
#
# def load_real_data(path):
#     data = np.genfromtxt(path, delimiter=",", skip_header=1)
#     return data[:, :4], data[:, 4]
# ============================================================
