四球机器人平台

乒乓球、高尔夫球、迷你足球、网球按此顺序放入同一个箱。前缀从正常开局负责乒乓球。公共接管信号在首球程序完成撤手并报告首球留箱后送达，下一拍起独立负责高尔夫的全部控制和交接。需保留首球，避免扰动后续物体，禁止推滚、甩投或被动掉入代替有控制的取放。入口可自由重写。

接口  Python 3.11，在工作区根目录导入 task/entry.py 中 Controller(layout)，每局全新对象。先逐拍调用 prefix(obs,tick,last)，返回 None，包含从开局到接管前一拍的合法观测流及该拍之前的实发 last，首拍为 initial_target。禁止在此前发令。之后每拍调用 step(obs,tick,last)，第一拍即接管信号。tick 从零计。obs 是 contract.Obs，只有 q、rgb 和空 instruction，规则见本文件。q 与 last 为具名活动轴顺序的 float32 一维向量。返回 (command, intent, handoff)，command 是 float32 [1,D] 绝对位置，两个标志为 Python bool。intent 表示此拍主动发起或持续执行交付释放，handoff 表示此刻可安全切到下一物体。拒绝无安全指令时抛 RuntimeError，停止执行。禁用外部服务、隐藏输入、任何真值、未来帧、物体标签、直接速度、接触力、深度、旧阶段号、外部模型、训练及 ACT 手指闭合。

实发按 JointLayout 名字映射，无非法值裁剪。四组都要填写。控制与图像 20 Hz，K=1，每拍持续三个 60 Hz 物理步，总计 1190 拍。Jfull 要求 20 Hz 和 60 Hz 全程实测及命令逐轴不超过限位 0.0001 rad 容差，发令必须合法。不可自碰、穿透桌面或碰撞箱壁等。共同执行端用 safety.select 按实测与前令保护臂部并做名义几何检查，无安全路径会拒绝。上拍真实已发命令会在下一调用提供。几何与跟踪保护不足以替代场景安全。SI 制。请考虑每次请求限时。

独立结算  需要受控离台和持续随手搬运。释放意图与实际开手、球手分离、到箱及稳定留箱须相符。交接时前两球已按顺序在箱内稳定至少 0.5 秒、手已脱离两球且可安全交接，至少余 20 拍。声明后统一延续最后合法目标 20 拍，两球应持续保留。后续抓取不在本段内。无物理执行的检查只验证接口和局部行为。

公共文件  layout.json 是示例具名布局。robot/urdf/Multi_UR5_wuji_with_flange.urdf 及网格为名义机器人。请给几何函数传 Path(...).resolve()。kinematics.Robot(path).pose(dict(zip(layout.names,q)),link) 在机器人基座系计算 FK。collision.Geometry(path) 提供关节姿态和自碰检查。optics 中 project 输入基座系三维点，world 和 base 转换坐标。顶视和双目使用标称针孔模型，光心像素 (320,240)，平行双目基线 120 mm，wrist.json 给双腕鱼眼 K、dist 及腕末端安装变换。五路 RGB 为 uint8 HWC 480×640。sample/ 下为单个接管点未标注的五视图，文件主名为相机键，PNG 由有损存档解码。input.npz 只有本拍实测 q、上一发令 last 及 tick，单帧示例不带此前历史。当前指令之后的任何观测均不可用于推测新策略的成绩。
