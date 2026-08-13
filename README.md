# MaixCAM 拼图视觉工程

基于 MaixCAM、OpenCV 和纯 CPU 几何求解的拼图视觉系统。工程面向横向 A4
纸场景：左侧为待取区，右侧为待拼区，中间使用黑色竖直线分隔。系统可检测
碎片、计算矩形拼法，并输出抓取位置与旋转角度供 STM32 或其他运动控制器使用。

> 当前版本：1.1.0。项目仍在现场调参阶段，使用前请阅读“算法限制”。

## 功能

- A4 纸检测、连续帧锁定与透视矫正。
- 分界线及白色/纹理碎片检测。
- 基于整边匹配、回溯搜索和矩形评分的四片拼图求解。
- 抓取点、目标位置及旋转角计算。
- 串口指令输出和放置结果复检。
- 可在电脑端运行几何求解冒烟测试。

## 文件

- `paper_detector.py`：A4 四角识别、连续帧锁定和透视矫正。
- `divider_detector.py`：A4 中部竖直分界线识别。
- `piece_detector.py`：低阈值 Canny 碎片轮廓、纹理密度和梯度直方图。
- `shape_features.py`：Hu 矩、归一化边长比和形状距离。
- `placement_verifier.py`：放置后目标局部 ROI 边缘复检。
- `puzzle_solver.py`：候选边穷举、回溯拼接、重叠检测和矩形评分。
- `visualizer.py`：显示识别轮廓、目标轮廓、抓取位置和旋转角。
- `main.py`：MaixCAM 模块化主程序。
- `test_solver.py`：电脑端几何求解冒烟测试。

## 推荐现场材料

- 使用橙色哑光横向 A4 纸。
- 中间画黑色竖直实线，宽度不超过 5 mm。
- 摄像头固定俯视并锁定曝光、白平衡和焦距。
- 碎片之间至少留出约 5 mm，不能重叠。

## MaixCAM 运行

本项目的设备端依赖由 MaixPy/MaixCAM 系统提供，包括 `maix`、`cv2` 和
`numpy`。将源码文件上传到 MaixCAM，进入项目目录后运行：

```sh
python main.py
```

默认会通过 `/dev/ttyS0`、115200 波特率连接 STM32。若暂时不使用串口，请在
`config.py` 中设置：

```python
UART_ENABLE = False
```

主画面中：

- 蓝色线：检测到的原始碎片。
- `W`：低纹理白色碎片；`G`：有图案/网格纹理碎片。
- 红点：源抓取点或目标抓取点。
- 彩色半透明多边形：回溯算法得到的右半区目标位置。
- 标签中的 `A`：该碎片从源姿态旋转到目标姿态所需角度。

串口接入 STM32 时，可把 `main.py` 的 `print_solution()` 替换为 UART 发送。
当前输出格式：

```text
SOLUTION,4,score,width,height
PLACE,id,target_grasp_x_mm,target_grasp_y_mm,rotation_deg
...
SOLUTION,END
```

## 电脑端测试

电脑端测试只覆盖几何求解器，不会启动 MaixCAM 摄像头和显示模块。建议使用
Python 3.7 或更高版本：

```sh
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python test_solver.py
```

Linux/macOS：

```sh
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python test_solver.py
```

测试成功时，末尾会显示 `Tests finished.`。

## 参数调整

现场主要调整 `config.py`：

- 白色碎片漏检：检查 `piece_detector.py` 中 HSV 的亮度下限 `115`。
- 轮廓顶点过多：增大 `approxPolyDP` 的 `0.012`。
- 正确边因测量误差无法匹配：适当增大 `EDGE_LENGTH_TOL_MM`。
- 错误拼法太多：减小边长容差，并提高最终矩形填充率要求。

## 当前 CPU 算法链

1. A4：饱和度通道大津二值化，最大合格四边形；Canny 备用。
2. 黑色竖分界线：X 方向 Sobel 梯度，按列投影并取双峰中点。
3. 碎片：低阈值 Canny 外轮廓、面积/实心度/顶点筛选。
4. 图案碎片：内部纹理密度与 8 方向梯度直方图。
5. 形状描述：Hu 矩与归一化边长比。
6. 放置验证：`verify_placement()` 在目标局部 ROI 重新检测边缘。

NPU 检测属于备用路线；当前工程不加载模型。只有 CPU 轮廓在现场仍不稳定时，
再增加训练好的 MobileNet/YOLO 模型接口。

## 算法限制

求解器以题目中的直边多边形为前提，通过整条边配对。如果测试碎片出现“一条长
边对应另一片的两条短边”的非整边匹配结构，需要进一步加入共线子边切分。
扑克牌图案目前参与碎片分割，但当前版本的最终解评分以几何矩形为主；若现场存在
多个几何上完全等价的解，需要再为候选接缝增加图案条带相似度评分。

## 项目结构

```text
.
├── main.py                 # MaixCAM 程序入口
├── config.py               # 摄像头、检测、求解器和串口参数
├── paper_detector.py       # A4 纸检测与透视矫正
├── divider_detector.py     # 中间分界线检测
├── piece_detector.py       # 碎片分割与跟踪
├── puzzle_solver.py        # 几何拼图求解器
├── placement_verifier.py   # 放置结果复检
├── visualizer.py           # 画面叠加显示
├── test_solver.py          # 电脑端冒烟测试
├── app.yaml                # MaixCAM 应用清单
└── requirements-dev.txt    # 电脑端测试依赖
```

## 贡献

欢迎通过 Issue 报告问题或提交 Pull Request。报告检测问题时，请尽量附上设备
型号、MaixPy 版本、现场光照、纸张与碎片照片，以及修改过的关键参数。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
