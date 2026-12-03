"""双臂协同画蝶：平面 2R 机械臂仿真。"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FPS = 30
LINKS = np.array([2.20, 2.48])  # 仿真长度单位
BASES = np.array([[-3.05, -1.38], [3.05, -1.38]])
HOME = np.array([[-1.88, -0.90], [1.88, -0.90]])
ELBOW_SIGNS = (-1, 1)
MIN_CLEARANCE = 0.26  # 两臂连杆中心线的最小允许间距


@dataclass
class Phase:
    name: str
    duration: float
    paths: tuple
    ink: tuple


def bezier_path(segments):
    """把三次贝塞尔曲线拼成一条折线，供弧长插值使用。"""
    t = np.linspace(0, 1, 101)[:, None]
    curves = []
    for start, ctrl1, ctrl2, end in np.asarray(segments, dtype=float):
        curve = (
            (1 - t)**3 * start + 3 * (1 - t)**2 * t * ctrl1
            + 3 * (1 - t) * t**2 * ctrl2 + t**3 * end
        )
        curves.append(curve if not curves else curve[1:])
    return np.concatenate(curves)


def plan():
    """定义右侧翅膀并镜像，同时为腹部安排独占中线的时间段。"""
    wing = bezier_path([
        ((.15, .65), (.40, 1.22), (1.35, 2.45), (2.27, 2.16)),
        ((2.27, 2.16), (2.72, 2.02), (2.56, 1.27), (2.23, 1.05)),
        ((2.23, 1.05), (2.02, .88), (1.70, .84), (1.47, .87)),
        ((1.47, .87), (1.91, .68), (2.31, .19), (1.98, -.14)),
        ((1.98, -.14), (1.64, -.50), (.90, -.41), (.64, -.11)),
        ((.64, -.11), (.42, .15), (.32, .28), (.15, .39)),
    ])
    detail = bezier_path([
        ((.58, .77), (.97, 1.40), (1.84, 1.92), (2.05, 1.62)),
        ((2.05, 1.62), (2.23, 1.32), (1.65, 1.04), (1.23, 1.04)),
        ((1.23, 1.04), (.93, 1.02), (.71, .88), (.58, .77)),
    ])
    angle = np.linspace(0, 2 * np.pi, 301)
    body = np.column_stack((.15 * np.cos(angle), .52 + .44 * np.sin(angle)))

    phases = []
    current = HOME.copy()

    def move(name, duration, targets):
        nonlocal current
        targets = np.asarray(targets)
        paths = tuple(np.array([start, end]) for start, end in zip(current, targets))
        phases.append(Phase(name, duration, paths, (False, False)))
        current = targets

    for curve, name, duration in (
        (wing, "Trace both wing outlines", 4.7),
        (detail, "Trace both wing markings", 2.6),
    ):
        paths = (curve * [-1, 1], curve)
        move("Position both pens", 1.55, [path[0] for path in paths])
        phases.append(Phase(name, duration, paths, (True, True)))
        current = np.array([path[-1] for path in paths])

    move("Clear the center for the left arm", 1.65, [body[0], HOME[1]])
    phases.append(Phase("Left arm draws the body", 1.8, (body, HOME[1:]), (True, False)))
    current = np.array([body[-1], HOME[1]])
    move("Lift pens and park", 1.65, HOME)
    move("Drawing complete", 1.35, HOME)
    return phases


def sample_path(path, progress):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if distance[-1] == 0:
        return np.repeat(path[:1], len(progress), axis=0)
    return np.column_stack([
        np.interp(progress * distance[-1], distance, coord) for coord in path.T
    ])


def inverse_kinematics(target, base, elbow_sign):
    """用余弦定理解平面两转动关节的角度，单位为弧度。"""
    x, y = target - base
    l1, l2 = LINKS
    cosine = (x*x + y*y - l1*l1 - l2*l2) / (2*l1*l2)
    if not -1 - 1e-12 <= cosine <= 1 + 1e-12:
        raise ValueError(f"末端目标不可达 {target}")
    q2 = elbow_sign * np.arccos(np.clip(cosine, -1, 1))
    q1 = np.arctan2(y, x) - np.arctan2(l2*np.sin(q2), l1 + l2*np.cos(q2))
    return np.array([q1, q2])


def forward_kinematics(joints, base):
    """由关节角计算底座、肘部和笔尖坐标。"""
    angle = np.cumsum(joints)
    offsets = LINKS[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return np.vstack((base, base + np.cumsum(offsets, axis=0)))


def point_segment_distance(point, start, end):
    segment = end - start
    ratio = np.clip(np.dot(point - start, segment) / np.dot(segment, segment), 0, 1)
    return np.linalg.norm(point - (start + ratio * segment))


def cross(first, second):
    return first[0]*second[1] - first[1]*second[0]


def segment_distance(a, b, c, d):
    """含相交情形的二维线段间距。"""
    divisor = cross(b - a, d - c)
    if abs(divisor) > 1e-12:
        t = cross(c - a, d - c) / divisor
        u = cross(c - a, b - a) / divisor
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0
    return min(
        point_segment_distance(a, c, d), point_segment_distance(b, c, d),
        point_segment_distance(c, a, b), point_segment_distance(d, a, b),
    )


def simulate(phases):
    frames = []
    max_error = 0.0
    min_distance = np.inf
    last_joints = None
    max_step = 0.0
    for phase_index, phase in enumerate(phases):
        progress = np.linspace(0, 1, round(FPS * phase.duration))
        progress = progress**3 * (10 - 15*progress + 6*progress**2)
        target_series = np.stack([sample_path(path, progress) for path in phase.paths], axis=1)
        for targets in target_series:
            joints = np.array([
                inverse_kinematics(target, base, sign)
                for target, base, sign in zip(targets, BASES, ELBOW_SIGNS)
            ])
            poses = np.array([forward_kinematics(q, base) for q, base in zip(joints, BASES)])
            max_error = max(max_error, np.linalg.norm(poses[:, -1] - targets, axis=1).max())
            distance = min(
                segment_distance(*poses[0, i:i+2], *poses[1, j:j+2])
                for i in range(2) for j in range(2)
            )
            min_distance = min(min_distance, distance)
            if min_distance < MIN_CLEARANCE:
                raise RuntimeError(f"第 {phase_index + 1} 阶段双臂间距不足：{distance:.3f}")
            if last_joints is not None:
                step = (joints - last_joints + np.pi) % (2*np.pi) - np.pi
                max_step = max(max_step, np.max(np.abs(step)))
            last_joints = joints
            frames.append((phase_index, joints, poses, distance))

    if max_error > 1e-9 or max_step > .1:
        raise RuntimeError(f"轨迹验证失败：末端误差 {max_error:.3g}，角度跳变 {max_step:.3g} rad")
    print(f"{len(frames)} frames, {len(frames)/FPS:.2f} s at {FPS} fps")
    print(f"Max FK error {max_error:.3e}; minimum arm separation {min_distance:.3f}")
    print(f"Max joint change per frame {np.degrees(max_step):.2f} deg")
    return frames


def mechanical_arm(board, colors):
    """用随关节刚体变换的二维零件绘制机械臂外壳。"""
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon
    from matplotlib.transforms import Affine2D

    shell, shade, highlight = colors
    edge, metal, pale = "#182832", "#647a85", "#d9e3e3"
    shoulder_transform, elbow_transform, wrist_transform = (Affine2D() for _ in range(3))

    def polygon(points, fill, transform, zorder, outline=edge, linewidth=1.2):
        part = Polygon(points, closed=True, facecolor=fill, edgecolor=outline,
                       linewidth=linewidth, joinstyle="round", zorder=zorder,
                       transform=transform + board.transData)
        board.add_patch(part)
        return part

    def disk(x, y, radius, fill, transform, zorder, outline=edge, linewidth=1.2):
        part = Circle((x, y), radius, facecolor=fill, edgecolor=outline,
                      linewidth=linewidth, zorder=zorder, transform=transform + board.transData)
        board.add_patch(part)
        return part

    # 底座固定在世界坐标系，肩部中心是第一个转轴。
    mounting = Affine2D()
    board.add_patch(FancyBboxPatch(
        (-.43, -.25), .86, .18, boxstyle="round,pad=0,rounding_size=.035",
        facecolor="#435964", edgecolor="#82979d", linewidth=1.1, zorder=3.1,
        transform=mounting + board.transData,
    ))
    polygon([(-.31, -.11), (-.26, .13), (-.15, .21), (.16, .21),
             (.26, .13), (.31, -.11)], metal, mounting, 3.2)
    for x in (-.34, .34):
        disk(x, -.156, .028, pale, mounting, 3.3, linewidth=.6)

    # 肩臂和前臂各有渐缩护罩、侧板及露出的连杆骨架。
    for i, transform in enumerate((shoulder_transform, elbow_transform)):
        length = LINKS[i]
        width = (.225, .177)[i]
        end = length - (.07, .21)[i]
        z = 4 + .7*i
        polygon([(-.03, -.09), (.24, -width), (.64, -width),
                 (end - .28, -.12), (end, -.08), (end, .085),
                 (end - .28, .115), (.66, width), (.23, width), (-.03, .12)],
                shell, transform, z)
        polygon([(.24, -width), (.64, -width), (end - .28, -.12),
                 (end, -.08), (end - .23, -.026), (.56, -width + .075)],
                shade, transform, z + .08, outline="none")
        polygon([(.30, width*.58), (.65, width*.67), (end - .27, .074),
                 (end - .65, -.024), (.45, -.043)],
                highlight, transform, z + .12, outline="none")
        for x in (.52, .65, .78):
            polygon([(x, -.019), (x + .058, -.014),
                     (x + .103, .055), (x + .047, .054)],
                    shade, transform, z + .18, outline="none")
        disk(end - .22, .008, .033, pale, transform, z + .2, linewidth=.7)

    # 肩部齿轮盖和肘部轴承盖随各自关节转动。
    for transform, radius, z in ((shoulder_transform, .249, 5.6), (elbow_transform, .202, 5.8)):
        disk(0, 0, radius, shade, transform, z)
        disk(0, 0, radius*.76, metal, transform, z + .05)
        disk(0, 0, radius*.45, shell, transform, z + .1)
        for angle in np.linspace(0, 2*np.pi, 5, endpoint=False):
            disk(radius*.59*np.cos(angle), radius*.59*np.sin(angle), .017,
                 pale, transform, z + .15, linewidth=.5)
        polygon([(-.06, -.025), (.065, -.025), (.065, .025), (-.06, .025)],
                highlight, transform, z + .2, outline="none")

    # 前端夹爪抱住笔套，绿色指示灯随抬落笔状态变化。
    polygon([(-.41, -.085), (-.27, -.085), (-.23, -.048),
             (-.105, -.048), (-.105, .048), (-.23, .048),
             (-.27, .085), (-.41, .085)], metal, wrist_transform, 5.5)
    for sign in (-1, 1):
        polygon([(-.31, sign*.125), (-.22, sign*.125), (-.12, sign*.075),
                 (-.12, sign*.039), (-.20, sign*.060), (-.31, sign*.060)],
                shell, wrist_transform, 6)
    polygon([(-.15, -.034), (-.075, -.031), (0, 0), (-.075, .031), (-.15, .034)],
            pale, wrist_transform, 6.1, linewidth=.8)
    lamp = disk(-.30, 0, .036, "#d8e4e4", wrist_transform, 6.2, linewidth=.7)

    def update(pose, pen_down):
        base, elbow, tip = pose
        upper, fore = elbow - base, tip - elbow
        angle_upper = np.arctan2(upper[1], upper[0])
        angle_fore = np.arctan2(fore[1], fore[0])
        mounting.clear().translate(*base)
        shoulder_transform.clear().rotate(angle_upper).translate(*base)
        elbow_transform.clear().rotate(angle_fore).translate(*elbow)
        wrist_transform.clear().rotate(angle_fore).translate(*tip)
        lamp.set_facecolor("#70f3a1" if pen_down else "#d8e4e4")

    return update


def visualise(phases, frames, video, preview, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.ticker import MultipleLocator
    from matplotlib import font_manager

    chinese_fonts = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                     "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei")
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((name for name in chinese_fonts if name in available_fonts), None)
    if chinese_font is None:
        raise RuntimeError("未找到中文字体，请安装思源黑体（Noto Sans CJK SC）后重试。")
    matplotlib.rcParams["font.family"] = chinese_font
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["toolbar"] = "None"

    dark, panel = "#111921", "#1b2630"
    white, muted = "#eef4f3", "#a5b8be"
    colors = ("#65ddc6", "#ffb86d")
    ink_colors = ("#087e76", "#b25719")
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=dark)
    if show:
        fig.canvas.manager.set_window_title("双臂协同绘制蝴蝶")
    fig.text(.064, .928, "双臂协同绘制蝴蝶", color=white, fontsize=30, weight="bold")
    fig.text(.066, .883, "平面机械臂仿真 · 每臂两个转动关节",
             color=muted, fontsize=12)

    board = fig.add_axes([.064, .145, .665, .672], facecolor=panel)
    board.set(xlim=(-4.88, 4.88), ylim=(-1.82, 2.78), aspect="equal")
    board.xaxis.set_major_locator(MultipleLocator(1))
    board.yaxis.set_major_locator(MultipleLocator(1))
    board.tick_params(colors=muted, length=0, labelsize=9)
    for spine in board.spines.values():
        spine.set_color("#3a4d56")
    board.add_patch(FancyBboxPatch(
        (-2.70, -.60), 5.40, 3.08, boxstyle="round,pad=0,rounding_size=.08",
        facecolor="#f7f2e8", edgecolor="#dfd5c3", zorder=0
    ))
    board.plot([0, 0], [-.47, 2.35], color="#c9c4b9", lw=1, dashes=(2, 5), zorder=1)
    board.set_xlabel("横向坐标（仿真单位）", color=muted, fontsize=10, labelpad=7)
    board.set_ylabel("纵向", color=muted, fontsize=10, labelpad=6)

    info = fig.add_axes([.762, .171, .183, .620], facecolor=panel)
    info.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    for spine in info.spines.values():
        spine.set_visible(False)

    def label(y, value, color=white, size=11, **kwargs):
        return info.text(.09, y, value, color=color, fontsize=size, va="top", **kwargs)

    label(.938, "当前阶段", muted, 9, weight="bold")
    phase_label = label(.874, "", size=13, weight="bold", linespacing=1.35)
    arm_labels = []
    for index, y in enumerate((.680, .444)):
        label(y, ("左机械臂", "右机械臂")[index], colors[index], 11, weight="bold")
        arm_labels.append(label(y - .053, "", size=10, linespacing=1.55))
    label(.215, "两臂连杆间距", muted, 9, weight="bold")
    separation_label = label(.169, "", size=12)
    time_label = label(.099, "", muted, 9)
    fig.patches.append(Rectangle((.064, .078), .881, .006, transform=fig.transFigure,
                                 facecolor="#3a4d56", edgecolor="none"))
    bar = Rectangle((.064, .078), 0, .006, transform=fig.transFigure,
                    facecolor=colors[0], edgecolor="none")
    fig.patches.append(bar)

    trails = {}
    for index, phase in enumerate(phases):
        for arm in range(2):
            if phase.ink[arm]:
                color = "#394957" if phase.name == "Left arm draws the body" else ink_colors[arm]
                line, = board.plot([], [], color=color, lw=2.8, solid_capstyle="round", zorder=2)
                trails[index, arm] = (line, np.array([
                    pose[arm, -1] for p, _, pose, _ in frames if p == index
                ]))

    update_arms = [
        mechanical_arm(board, ("#51c6b2", "#227e78", "#a2f4de")),
        mechanical_arm(board, ("#eca356", "#a85427", "#ffe0a4")),
    ]

    phase_starts = {}
    for i, (phase_index, _, _, _) in enumerate(frames):
        phase_starts.setdefault(phase_index, i)

    descriptions = {
        "Position both pens": "双臂抬笔定位",
        "Trace both wing outlines": "双臂同步画翅膀",
        "Trace both wing markings": "双臂同步画翼纹",
        "Clear the center for the left arm": "右臂退让，左臂就位",
        "Left arm draws the body": "左臂绘制蝶身",
        "Lift pens and park": "双臂抬笔归位",
        "Drawing complete": "绘制完成",
    }

    def draw(frame_index):
        index, joints, poses, distance = frames[frame_index]
        phase = phases[index]
        for (trail_phase, _), (line, points) in trails.items():
            count = np.clip(frame_index - phase_starts[trail_phase] + 1, 0, len(points))
            line.set_data(*points[:count].T)
        for arm, pose in enumerate(poses):
            update_arms[arm](pose, phase.ink[arm])
            shoulder, elbow = np.degrees(joints[arm])
            state = "落笔 · 绘制" if phase.ink[arm] else "抬笔"
            arm_labels[arm].set_text(f"{state}\n肩关节  {shoulder:+.1f}°\n肘关节  {elbow:+.1f}°")
        phase_label.set_text(descriptions[phase.name])
        separation_label.set_text(f"{distance:.2f} 仿真单位")
        time_label.set_text(f"{(frame_index+1)/FPS:05.2f} / {len(frames)/FPS:.2f} 秒")
        bar.set_width(.881 * (frame_index + 1) / len(frames))

    if video:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = FFMpegWriter(
            fps=FPS, codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"],
        )
        with writer.saving(fig, str(video), dpi=100):
            for frame_index in range(len(frames)):
                draw(frame_index)
                writer.grab_frame()
        print(f"Saved {video}")
    if preview:
        draw(len(frames) - 1)
        fig.savefig(preview, dpi=100)
        print(f"Saved {preview}")
    if show:
        animation = FuncAnimation(fig, draw, frames=len(frames), interval=1000/FPS,
                                  repeat=True, cache_frame_data=False)
        plt.show()
        return animation
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="打开循环播放的仿真窗口")
    parser.add_argument("--video", type=Path, help="导出 MP4 文件")
    parser.add_argument("--preview", type=Path, help="导出完成画面的 PNG")
    parser.add_argument("--check", action="store_true", help="运行轨迹和运动学验证")
    args = parser.parse_args()
    phases = plan()
    frames = simulate(phases)
    if not args.check or args.show or args.video or args.preview:
        show = args.show or not (args.video or args.preview)
        visualise(phases, frames, args.video, args.preview, show)


if __name__ == "__main__":
    main()

