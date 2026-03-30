import os
import cv2
import tqdm
import numpy as np


# =========================
# 配置区
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(BASE_DIR, "001.mp4")
REFERENCE_IMAGE_PATH = os.path.join(BASE_DIR, "reference.png")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
DEBUG_DIR = os.path.join(BASE_DIR, "debug")

# 是否尝试使用 CUDA
USE_CUDA = True

# 每隔几帧处理一次
FRAME_SKIP = 2

# 连续命中多少帧，才认为是一个有效片段
MIN_CONSECUTIVE = 12

# 导出视频前后补帧
PAD_FRAMES_BEFORE = 10
PAD_FRAMES_AFTER = 12

# 是否保存调试图
SAVE_DEBUG_MASK = False
SAVE_DEBUG_EVERY_N_FRAMES = 60

# 是否打印候选目标信息
VERBOSE_CANDIDATE = False

# 是否启用 ROI
USE_ROI = True

# 基于你这张参考图的经验 ROI
# 只保留主要比赛区域，去掉过多观众席、广告牌、底部文字区
ROI = (220, 120, 1710, 930)  # x1, y1, x2, y2

# HSV 阈值（网球黄绿色）
LOWER_HSV = np.array([18, 70, 90], dtype=np.uint8)
UPPER_HSV = np.array([45, 255, 255], dtype=np.uint8)

# 形态学核
KERNEL_SIZE = 3

# 连通域 / 轮廓筛选参数
MIN_BALL_AREA = 6
MAX_BALL_AREA = 180
MIN_ASPECT_RATIO = 0.55
MAX_ASPECT_RATIO = 1.60
MIN_BALL_WIDTH = 2
MAX_BALL_WIDTH = 28
MIN_BALL_HEIGHT = 2
MAX_BALL_HEIGHT = 28

# 单帧内至少检测到多少个候选球，才算命中
MIN_CANDIDATES_TO_HIT = 1

# 允许的最大候选个数
# 太多一般说明阈值炸了，整帧都有类似颜色
MAX_CANDIDATES_TO_HIT = 8


# =========================
# CUDA 检查
# =========================
def cuda_available():
    try:
        if not hasattr(cv2, "cuda"):
            return False
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False


# =========================
# 读取参考图（主要做尺寸确认）
# =========================
def load_reference_image(path):
    if not os.path.exists(path):
        print(f"[警告] 未找到参考图: {path}")
        return None

    img = cv2.imread(path)
    if img is None:
        print(f"[警告] 参考图读取失败: {path}")
        return None

    print(f"[信息] 已加载参考图: {path}, shape={img.shape}")
    return img


# =========================
# ROI 裁剪
# =========================
def crop_roi(frame, roi):
    x1, y1, x2, y2 = roi
    h, w = frame.shape[:2]

    x1 = max(0, min(x1, w - 1))
    x2 = max(1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(1, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI 无效，请检查 ROI 坐标")

    return frame[y1:y2, x1:x2]


# =========================
# CPU 版 HSV + mask
# =========================
def make_mask_cpu(frame_bgr, lower_hsv, upper_hsv, kernel):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# =========================
# GPU 版 HSV + mask
# 注意：很多环境虽然有 NVIDIA 卡，但 OpenCV 不一定带 CUDA
# 如果失败，会自动退回 CPU
# =========================
def make_mask_gpu(frame_bgr, lower_hsv, upper_hsv, kernel):
    gpu_frame = cv2.cuda_GpuMat()
    gpu_frame.upload(frame_bgr)

    gpu_hsv = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2HSV)
    hsv = gpu_hsv.download()

    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# =========================
# 参考图 / 固定机位约束：
# 把明显不可能是球的区域直接屏蔽掉
# 坐标基于 ROI 内部坐标
# =========================
def apply_static_exclusion_mask(mask):
    h, w = mask.shape[:2]

    # 1) 顶部广告牌和观众区域
    top_h = int(h * 0.10)
    mask[0:top_h, :] = 0

    # 2) 底部大字 / 底部近景区域
    bottom_h = int(h * 0.14)
    mask[h - bottom_h:h, :] = 0

    # 3) 左侧边缘区域（球童 / 观众方向）
    left_w = int(w * 0.06)
    mask[:, 0:left_w] = 0

    # 4) 右侧边缘区域（裁判椅 / 广告牌方向）
    right_w = int(w * 0.11)
    mask[:, w - right_w:w] = 0

    # 5) ROI 内顶部左右角落再抹掉一点
    corner_h = int(h * 0.20)
    corner_w = int(w * 0.16)
    mask[0:corner_h, 0:corner_w] = 0
    mask[0:corner_h, w - corner_w:w] = 0

    return mask


# =========================
# 几何位置约束
# 候选点太靠近边缘、太靠近底部大字区域、太靠近顶部广告区，直接丢弃
# =========================
def is_reasonable_position(cx, cy, w, h):
    margin_x = max(20, int(w * 0.03))
    top_limit = int(h * 0.06)
    bottom_limit = int(h * 0.90)

    if cx < margin_x or cx > (w - margin_x):
        return False
    if cy < top_limit or cy > bottom_limit:
        return False

    return True


# =========================
# 从 mask 中找球候选
# =========================
def detect_ball_candidates(mask, roi_frame=None, verbose=False):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = mask.shape[:2]
    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_BALL_AREA or area > MAX_BALL_AREA:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        if bw < MIN_BALL_WIDTH or bw > MAX_BALL_WIDTH:
            continue
        if bh < MIN_BALL_HEIGHT or bh > MAX_BALL_HEIGHT:
            continue

        aspect_ratio = bw / float(bh)
        if not (MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO):
            continue

        cx = x + bw / 2.0
        cy = y + bh / 2.0

        if not is_reasonable_position(cx, cy, w, h):
            continue

        # 圆形度可选约束
        perimeter = cv2.arcLength(cnt, True)
        circularity = 0.0
        if perimeter > 1e-6:
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)

        # 球通常比较接近圆，但运动模糊会降低圆形度
        if circularity < 0.15:
            continue

        candidate = {
            "x": x,
            "y": y,
            "w": bw,
            "h": bh,
            "cx": cx,
            "cy": cy,
            "area": area,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity,
        }
        candidates.append(candidate)

    if verbose and candidates:
        print(f"[候选] 数量={len(candidates)}")
        for c in candidates[:10]:
            print(
                f"  area={c['area']:.1f}, rect=({c['x']},{c['y']},{c['w']},{c['h']}), "
                f"center=({c['cx']:.1f},{c['cy']:.1f}), "
                f"ratio={c['aspect_ratio']:.2f}, circ={c['circularity']:.2f}"
            )

    return candidates


# =========================
# 调试图保存
# =========================
def save_debug_image(frame_roi, mask, candidates, frame_number, debug_dir):
    os.makedirs(debug_dir, exist_ok=True)

    vis = frame_roi.copy()

    for c in candidates:
        x, y, w, h = c["x"], c["y"], c["w"], c["h"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(vis, (int(c["cx"]), int(c["cy"])), 2, (0, 0, 255), -1)

    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([vis, mask_bgr])

    output_path = os.path.join(debug_dir, f"debug_{frame_number:06d}.jpg")
    cv2.imwrite(output_path, combined)


# =========================
# 处理视频，检测命中帧
# =========================
def process_video(
    video_path,
    lower_hsv,
    upper_hsv,
    use_cuda=False,
    use_roi=False,
    roi=None,
    frame_skip=1,
    save_debug=False,
    debug_every_n=60,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    debug_counts = []
    hit_frames = []

    actual_use_cuda = False
    if use_cuda and cuda_available():
        actual_use_cuda = True
        print("[信息] 检测到 CUDA，尝试 GPU 路径")
    else:
        print("[信息] 未使用 CUDA，走 CPU 路径")

    for frame_number in tqdm.tqdm(range(total_frames), desc="processing"):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_skip > 1 and frame_number % frame_skip != 0:
            continue

        if use_roi and roi is not None:
            frame_roi = crop_roi(frame, roi)
        else:
            frame_roi = frame

        try:
            if actual_use_cuda:
                mask = make_mask_gpu(frame_roi, lower_hsv, upper_hsv, kernel)
            else:
                mask = make_mask_cpu(frame_roi, lower_hsv, upper_hsv, kernel)
        except Exception as e:
            if actual_use_cuda:
                print(f"[警告] GPU 路径失败，自动切回 CPU: {e}")
                actual_use_cuda = False
                mask = make_mask_cpu(frame_roi, lower_hsv, upper_hsv, kernel)
            else:
                raise

        # 固定镜头的空间约束
        mask = apply_static_exclusion_mask(mask)

        candidates = detect_ball_candidates(
            mask,
            roi_frame=frame_roi,
            verbose=VERBOSE_CANDIDATE
        )

        candidate_count = len(candidates)
        debug_counts.append((frame_number, candidate_count))

        # 候选目标数量合理，才算命中
        if MIN_CANDIDATES_TO_HIT <= candidate_count <= MAX_CANDIDATES_TO_HIT:
            hit_frames.append(frame_number)

        if save_debug and (frame_number % debug_every_n == 0):
            save_debug_image(frame_roi, mask, candidates, frame_number, DEBUG_DIR)

    cap.release()
    return debug_counts, hit_frames


# =========================
# 把离散命中帧分组为连续片段
# =========================
def group_consecutive_frames(hit_frames, min_consecutive=12, max_gap=None):
    if not hit_frames:
        return []

    if max_gap is None:
        max_gap = FRAME_SKIP

    sorted_frames = sorted(hit_frames)
    segments = []
    current_segment = [sorted_frames[0]]

    for frame in sorted_frames[1:]:
        if frame - current_segment[-1] <= max_gap:
            current_segment.append(frame)
        else:
            if len(current_segment) >= min_consecutive:
                segments.append((current_segment[0], current_segment[-1]))
            current_segment = [frame]

    if len(current_segment) >= min_consecutive:
        segments.append((current_segment[0], current_segment[-1]))

    return segments


# =========================
# 可选：合并相近片段
# =========================
def merge_close_segments(segments, merge_gap=20):
    if not segments:
        return []

    merged = [segments[0]]

    for current in segments[1:]:
        prev_start, prev_end = merged[-1]
        cur_start, cur_end = current

        if cur_start - prev_end <= merge_gap:
            merged[-1] = (prev_start, max(prev_end, cur_end))
        else:
            merged.append(current)

    return merged


# =========================
# 导出视频片段
# =========================
def extract_video_segments(input_path, segments, output_dir):
    if not segments:
        print("[结果] 未找到符合条件的连续片段")
        return

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for i, (start_frame, end_frame) in enumerate(segments, 1):
        start_frame = max(0, start_frame - PAD_FRAMES_BEFORE)
        end_frame = min(total_frames - 1, end_frame + PAD_FRAMES_AFTER)

        output_path = os.path.join(output_dir, f"{i:03d}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        current_frame = start_frame
        while current_frame <= end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            current_frame += 1

        out.release()
        print(f"[导出] 已保存: {output_path} | 帧范围: {start_frame}-{end_frame}")

    cap.release()


# =========================
# 打印统计信息
# =========================
def print_stats(debug_counts, hit_frames, segments):
    print("\n========== 统计信息 ==========")
    print(f"处理到的有效帧数: {len(debug_counts)}")
    print(f"命中帧数量: {len(hit_frames)}")
    print(f"切片数量: {len(segments)}")

    if debug_counts:
        only_counts = [c for _, c in debug_counts]
        print(f"候选数量最小值: {min(only_counts)}")
        print(f"候选数量最大值: {max(only_counts)}")
        print(f"候选数量平均值: {sum(only_counts) / len(only_counts):.2f}")

    if segments:
        for idx, (s, e) in enumerate(segments, 1):
            print(f"片段{idx}: {s} -> {e} ({e - s + 1}帧)")


# =========================
# 主函数
# =========================
def main():
    print("[启动] 网球视频切片开始")
    print(f"[路径] VIDEO_PATH = {VIDEO_PATH}")
    print(f"[路径] REFERENCE_IMAGE_PATH = {REFERENCE_IMAGE_PATH}")
    print(f"[路径] OUTPUT_DIR = {OUTPUT_DIR}")

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"未找到视频文件: {VIDEO_PATH}")

    # 参考图只做参考和尺寸检查
    ref_img = load_reference_image(REFERENCE_IMAGE_PATH)
    if ref_img is not None:
        print("[信息] 参考图已读取，将按固定机位约束进行处理")

    debug_counts, hit_frames = process_video(
        video_path=VIDEO_PATH,
        lower_hsv=LOWER_HSV,
        upper_hsv=UPPER_HSV,
        use_cuda=USE_CUDA,
        use_roi=USE_ROI,
        roi=ROI,
        frame_skip=FRAME_SKIP,
        save_debug=SAVE_DEBUG_MASK,
        debug_every_n=SAVE_DEBUG_EVERY_N_FRAMES,
    )

    segments = group_consecutive_frames(
        hit_frames=hit_frames,
        min_consecutive=MIN_CONSECUTIVE,
        max_gap=FRAME_SKIP,
    )

    segments = merge_close_segments(segments, merge_gap=20)

    print_stats(debug_counts, hit_frames, segments)
    extract_video_segments(VIDEO_PATH, segments, OUTPUT_DIR)

    print("[完成] 处理结束")


if __name__ == "__main__":
    main()