# -*- coding: utf-8 -*-
"""
第三次作业：分块人脸识别系统
用纯 numpy 实现多种分块策略，比较：识别耗时、误匹配率(FAR)、漏匹配率(FRR)
运行：python face_recognition.py
"""
import json                                  # 导出网页交互需要的分数数据
import time                                  # 统计识别耗时
import numpy as np                           # 图像与向量计算

# ==================== 1. 参数区（想调实验只改这里）====================
SEED = 7                                     # 随机种子，保证结果可复现
N_PERSON = 12                                # 人数
N_IMG = 10                                   # 每人图像数（前 6 张注册，后 4 张测试）
IMG_SIZE = 40                                # 人脸图像尺寸 40x40
REGISTER_N = 6                               # 每人用于注册的图像数
BLOCKS = [1, 2, 3, 4, 5, 8]                  # 分块策略：g×g 网格
THRESHOLD = 0.99                             # 判定为同一人的相似度阈值（调它看 FAR/FRR 权衡）
RNG = np.random.default_rng(SEED)

# ==================== 2. 生成模拟人脸数据集 ====================
# 真实项目：把 faces/labels 换成自己采集的人脸图（40x40 灰度矩阵）即可，后续代码不用改
# 先固定每个人的"长相参数"：同一个人 10 张图共用这套参数，只叠加表情和噪声
PERSON = {
    "base": RNG.uniform(0.3, 0.9, size=(N_PERSON, 3)),       # 脸部/眼睛/嘴巴亮度
    "eye_dx": RNG.integers(3, 12, size=N_PERSON),            # 眼距
    "eye_y": RNG.integers(10, 22, size=N_PERSON),            # 眼睛高度
    "mouth_y": RNG.integers(24, 35, size=N_PERSON),          # 嘴巴高度
    "face_w": RNG.integers(9, 18, size=N_PERSON),            # 脸宽
}

def make_face(pid, rng):
    """画一张 40x40 模拟人脸：用该人固定长相，叠加表情宽窄与拍摄噪声"""
    base = PERSON["base"][pid]
    eye_dx, eye_y = PERSON["eye_dx"][pid], PERSON["eye_y"][pid]
    mouth_y, face_w = PERSON["mouth_y"][pid], PERSON["face_w"][pid]
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=float)
    cy, cx = IMG_SIZE // 2, IMG_SIZE // 2
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    ellipse = ((xx - cx) / face_w) ** 2 + ((yy - cy) / (face_w + 4)) ** 2 <= 1
    img[ellipse] = base[0]
    for ex in (cx - eye_dx, cx + eye_dx):
        eye = ((xx - ex) / 3) ** 2 + ((yy - eye_y) / 2) ** 2 <= 1
        img[eye] = base[1] * 0.25
    # 嘴巴宽度随表情略有变化，制造"同一个人的不同照片"
    mouth = (abs(yy - mouth_y) <= 1) & (abs(xx - cx) <= 4 + (rng.random() - 0.5) * 2)
    img[mouth] = base[2] * 0.4
    img += rng.normal(0, 0.008, img.shape)                   # 拍摄噪声
    return np.clip(img, 0, 1)

faces, labels = [], []
for pid in range(N_PERSON):
    for i in range(N_IMG):
        faces.append(make_face(pid, RNG))
        labels.append(pid)
faces = np.array(faces)
labels = np.array(labels)

all_idx = np.arange(len(labels))
reg_idx = [i for i in all_idx if i % N_IMG < REGISTER_N]     # 前 6 张注册
test_idx = [i for i in all_idx if i % N_IMG >= REGISTER_N]    # 后 4 张测试
reg_faces, reg_labels = faces[reg_idx], labels[reg_idx]
test_faces, test_labels = faces[test_idx], labels[test_idx]

# ==================== 3. 分块特征提取 ====================
def block_feature(img, g):
    """把图像切成 g×g 块，每块取平均灰度 → 得到 g×g 维向量，相当于把人脸降采样
    分块越细，保留的五官位置信息越多，区分度越强"""
    h, w = img.shape
    bh, bw = h // g, w // g
    return np.array([img[i*bh:(i+1)*bh, j*bw:(j+1)*bw].mean()
                     for i in range(g) for j in range(g)])

def similarity(a, b):
    """用归一化欧氏距离转相似度：越像 → 距离越小 → 相似度越接近 1"""
    dist = np.linalg.norm(a - b) / np.sqrt(len(a))
    return 1.0 / (1.0 + dist)

def build_templates(g):
    """注册阶段：每个人取 6 张注册图的特征均值作为模板"""
    return {p: np.mean([block_feature(faces[i], g) for i in reg_idx if labels[i] == p], axis=0)
            for p in range(N_PERSON)}

def recognize(img, templates, g, threshold):
    """识别一张图：返回 (判定标签, 与最佳模板相似度, 耗时ms)"""
    t0 = time.perf_counter()
    feat = block_feature(img, g)               # 分块特征提取
    keys = list(templates.keys())
    sims = np.array([similarity(feat, templates[k]) for k in keys])   # 与所有模板比对
    best = int(np.argmax(sims))
    sim = float(sims[best])
    elapsed = (time.perf_counter() - t0) * 1000
    pred = keys[best] if sim >= threshold else -1   # -1 = 拒绝，没找到匹配的人
    return pred, sim, elapsed

# ==================== 4. 跑对照实验 ====================
results = []
for g in BLOCKS:
    templates = build_templates(g)
    pos_sim, neg_sim, times = [], [], []
    for f, lab in zip(test_faces, test_labels):
        feat = block_feature(f, g)
        pred, sim, ms = recognize(f, templates, g, THRESHOLD)
        times.append(ms)
        pos_sim.append(float(similarity(feat, templates[lab])))                    # 本人：正样本分数
        neg_sim.append(max(float(similarity(feat, templates[k])) for k in templates if k != lab))  # 最像的别人：负样本分数
    n = len(test_labels)
    # 标准定义：FAR=冒名者分数≥阈值被误收；FRR=本人分数<阈值被误拒
    fa = sum(s >= THRESHOLD for s in neg_sim)
    fr = sum(s < THRESHOLD for s in pos_sim)
    correct = sum(1 for a, b in zip(pos_sim, neg_sim) if a >= THRESHOLD and a > b)
    results.append({
        "g": g,
        "acc": round(correct / n, 4),
        "far": round(fa / n, 4),
        "frr": round(fr / n, 4),
        "time": round(float(np.mean(times)), 4),
        "pos_sim": [round(x, 4) for x in pos_sim],
        "neg_sim": [round(x, 4) for x in neg_sim],
    })

print("分块策略对照（阈值=%.2f，注册 %d 人 × %d 张，测试 %d 张）" % (THRESHOLD, N_PERSON, REGISTER_N, len(test_labels)))
print(f"{'分块':<8}{'准确率':<10}{'误匹配FAR':<12}{'漏匹配FRR':<12}{'耗时ms':<10}")
for r in results:
    print(f"{str(r['g'])+'x'+str(r['g']):<8}{r['acc']:<10.3f}{r['far']:<12.3f}{r['frr']:<12.3f}{r['time']:<10.4f}")

# ==================== 5. 导出网页交互数据 ====================
with open("face_data.json", "w", encoding="utf-8") as fp:
    json.dump({"threshold": THRESHOLD, "results": results}, fp, ensure_ascii=False)
print("已导出 face_data.json（网页拖阈值时实时重算 FAR / FRR）")

# ==================== 6. 生成 SVG 矢量图 ====================
def svg_bars(pairs, title, ymax, fmt="{:.3f}"):
    """pairs: [(label, value), ...] 画横向柱状图"""
    W, H, L, R, T, B = 620, 260, 74, 20, 34, 36
    colors = ["#0f766e", "#14b8a6", "#5ebfae", "#8fd0c2", "#b7ddd3", "#d6ece5"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img">',
             f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="{L}" y="22" font-family="sans-serif" font-size="13" font-weight="bold" fill="#15231f">{title}</text>']
    n = len(pairs)
    gap = (H - T - B) / n
    for i, (lab, val) in enumerate(pairs):
        y = T + i * gap + gap * 0.2
        bh = gap * 0.6
        bw = (W - L - R) * min(val / ymax, 1)
        parts.append(f'<text x="{L-8}" y="{y+bh*0.72:.1f}" font-family="sans-serif" font-size="11" fill="#4c5f58" text-anchor="end">{lab}</text>')
        parts.append(f'<rect x="{L}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{colors[i%len(colors)]}"/>')
        parts.append(f'<text x="{L+bw+6:.1f}" y="{y+bh*0.72:.1f}" font-family="sans-serif" font-size="10" fill="#8a9a93">{fmt.format(val)}</text>')
    parts.append('</svg>')
    return "".join(parts)

svg_acc = svg_bars([(f"{r['g']}x{r['g']}", r["acc"]) for r in results], "不同分块策略的识别准确率", 1.0)
svg_time = svg_bars([(f"{r['g']}x{r['g']}", r["time"]) for r in results], "单张识别耗时（ms）", max(r["time"] for r in results) * 1.25, "{:.3f} ms")
svg_err = svg_bars([(f"{r['g']}x{r['g']}", r["far"]) for r in results], "误匹配率 FAR（阈值 0.98，越低越好）", max(max(r["far"] for r in results), 0.01) * 1.3)

for name, content in [("face_accuracy.svg", svg_acc), ("face_time.svg", svg_time), ("face_far.svg", svg_err)]:
    with open("assets/img/" + name, "w", encoding="utf-8") as fp:
        fp.write(content)
print("已生成 3 张矢量图：face_accuracy.svg / face_time.svg / face_far.svg")
