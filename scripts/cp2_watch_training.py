#!/usr/bin/env python3
"""Theo dõi quá trình train BEVFusion-TrackFormer (phương án B) ngay trong terminal.

Cách dùng (chạy trong một terminal riêng, train vẫn chạy nền):

    conda activate ai_core
    python scripts/cp2_watch_training.py artifacts/checkpoint_2/phase_04/train_large_temporal --plot

Màn hình tự làm mới mỗi 15 giây; nhấn Ctrl+C để thoát màn hình theo dõi
(việc train KHÔNG bị dừng). ``--plot`` ghi thêm ảnh ``loss_curve.png`` vào thư
mục train, mở bằng VS Code để xem biểu đồ (ảnh tự cập nhật).

Chỉ đọc các file mà script train ghi ra: progress.json, train_steps.jsonl,
train_log.jsonl. Không ảnh hưởng gì đến việc train.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BARS = "▁▂▃▄▅▆▇█"


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        pass
    return rows


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "đang tính..."
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h} giờ {m:02d} phút" if h else f"{m} phút {s:02d} giây"


def sparkline(values: list[float], width: int = 60) -> str:
    if not values:
        return ""
    if len(values) > width:  # average consecutive values into `width` buckets
        size = len(values) / width
        buckets = []
        for i in range(width):
            chunk = values[int(i * size): max(int((i + 1) * size), int(i * size) + 1)]
            buckets.append(sum(chunk) / len(chunk))
        values = buckets
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(BARS[min(int((v - lo) / span * (len(BARS) - 1)), len(BARS) - 1)] for v in values)


def gpu_status() -> str:
    if not shutil.which("nvidia-smi"):
        return "không đọc được (không có nvidia-smi)"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().split(",")
        util, used, total, temp = (x.strip() for x in out)
        return f"đang dùng {util}% sức tính, bộ nhớ {int(used) / 1024:.1f}/{int(total) / 1024:.1f} GB, nhiệt độ {temp}°C"
    except Exception:  # noqa: BLE001 - monitoring must never crash
        return "không đọc được"


def save_plot(run_dir: Path, rows: list[dict], epochs: list[dict]) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    steps = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(steps, [r["loss"] for r in rows], color="#3366cc", linewidth=1)
    axes[0].set_title("Tổng lỗi (càng thấp càng tốt)")
    axes[1].plot(steps, [r["cls_d5"] for r in rows], label="lỗi phân loại", color="#dc3912", linewidth=1)
    axes[1].plot(steps, [r["box_d5"] for r in rows], label="lỗi vị trí/kích thước hộp", color="#ff9900", linewidth=1)
    axes[1].set_title("Hai thành phần lỗi")
    axes[1].legend()
    axes[2].plot(steps, [100 * r["track_kept_ratio"] for r in rows], color="#109618", linewidth=1)
    axes[2].set_title("% đối tượng được giữ đúng ID qua frame")
    for ax in axes:
        ax.set_xlabel("bước train")
        ax.grid(alpha=0.3)
    for e in epochs:  # vertical marker at the end of each pass
        end = sum(x["steps"] for x in epochs[: e["epoch"] + 1])
        for ax in axes:
            ax.axvline(end, color="grey", linestyle=":", linewidth=0.8)
    fig.tight_layout()
    path = run_dir / "loss_curve.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def render(run_dir: Path, plot: bool) -> str:
    progress = read_json(run_dir / "progress.json")
    rows = read_jsonl(run_dir / "train_steps.jsonl")
    epochs = read_jsonl(run_dir / "train_log.jsonl")
    width = min(shutil.get_terminal_size((100, 30)).columns, 110)
    lines = ["=" * width, "  THEO DÕI TRAIN PHƯƠNG ÁN B  (bộ theo dõi đối tượng học được, BEVFusion dùng nguyên)", "=" * width]
    if progress is None:
        lines.append(f"Chưa có file tiến độ trong {run_dir}. Script train có thể đang nạp dữ liệu (1-2 phút đầu).")
        return "\n".join(lines)
    status_text = {
        "starting": "đang khởi động (nạp dữ liệu, model)",
        "training": "ĐANG TRAIN",
        "finished": "ĐÃ TRAIN XONG",
        "failed": "BỊ LỖI, đã dừng",
        "stopped": "đã bị dừng bằng tay",
    }.get(progress["status"], progress["status"])
    updated = dt.datetime.strptime(progress["updated_at"], "%Y-%m-%d %H:%M:%S")
    stale = (dt.datetime.now() - updated).total_seconds()
    lines.append(f"Trạng thái : {status_text}   (cập nhật lần cuối {progress['updated_at']}, {int(stale)} giây trước)")
    if progress["status"] == "training" and stale > 300:
        lines.append("  CHÚ Ý: hơn 5 phút không có cập nhật mới, quá trình train có thể đã dừng bất thường.")
    if progress.get("error"):
        lines.append(f"  Lỗi: {progress['error']}")
    lines.append(f"Dữ liệu    : {progress['train_scenes']} scene, {progress['train_frames']} frame -> {progress['clips_per_epoch']} đoạn 3 frame mỗi lượt")
    done, total = progress["step"], progress["total_steps"]
    frac = done / max(total, 1)
    bar_w = max(width - 30, 20)
    lines.append(f"Tiến độ    : [{'#' * int(frac * bar_w)}{'.' * (bar_w - int(frac * bar_w))}] {100 * frac:5.1f}%")
    lines.append(f"             lượt {progress['epoch']}/{progress['epochs']}, bước {done}/{total}")
    eta = progress.get("eta_s")
    rate = progress.get("sec_per_step")
    if progress["status"] == "finished":
        remaining = "đã xong"
    else:
        finish = (dt.datetime.now() + dt.timedelta(seconds=eta)).strftime("%H:%M") if eta else "?"
        remaining = f"còn khoảng {fmt_duration(eta)} (xong lúc ~{finish})"
    lines.append(f"Thời gian  : đã chạy {fmt_duration(progress['elapsed_s'])}, {remaining}" + (f", {rate:.2f} giây/bước" if rate else ""))
    lines.append(f"GPU        : {gpu_status()}")
    lines.append("-" * width)
    if rows:
        k = max(1, min(10, len(rows) // 3))  # non-overlapping "start" and "now" windows
        recent, first = rows[-k:], rows[:k]
        avg = lambda rs, k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
        loss_now, loss_start = avg(recent, "loss"), avg(first, "loss")
        change = 100 * (loss_now - loss_start) / max(loss_start, 1e-9)
        lines.append(f"Tổng lỗi (loss)        : {loss_now:7.3f}   (lúc đầu {loss_start:.3f}, {'giảm' if change < 0 else 'tăng'} {abs(change):.0f}%)")
        lines.append(f"  - lỗi phân loại      : {avg(recent, 'cls_d5'):7.3f}   (đoán sai có/không có đối tượng, sai loại)")
        lines.append(f"  - lỗi vị trí hộp     : {avg(recent, 'box_d5'):7.3f}   (lệch vị trí, kích thước, hướng, vận tốc)")
        lines.append(f"Giữ đúng ID qua frame  : {100 * avg(recent, 'track_kept_ratio'):6.1f}%   (đối tượng thật được 'thẻ theo dõi' cũ giữ tiếp)")
        lines.append(f"Tốc độ học hiện tại    : {recent[-1]['lr_new']:.2e} (phần mới), {recent[-1]['lr_pretrained']:.2e} (phần lấy từ UniAD)")
        lines.append("")
        lines.append("Đường đi của tổng lỗi từ đầu đến giờ (thấp dần là tốt):")
        lines.append("  " + sparkline([r["loss"] for r in rows], width - 4))
    else:
        lines.append("Chưa có số liệu (số liệu đầu tiên xuất hiện sau ~10 bước).")
    if epochs:
        lines.append("-" * width)
        lines.append("Kết quả từng lượt (1 lượt = đi qua toàn bộ dữ liệu một lần):")
        lines.append(f"  {'lượt':>5} {'thời gian':>12} {'tổng lỗi':>9} {'phân loại':>10} {'vị trí':>8} {'giữ ID':>8}")
        for e in epochs:
            lines.append(f"  {e['epoch'] + 1:>5} {fmt_duration(e['sec']):>12} {e['loss']:>9.3f} {e['cls_d5']:>10.3f} {e['box_d5']:>8.3f} {100 * e['track_query_match_ratio']:>7.1f}%")
    if plot and rows:
        path = save_plot(run_dir, rows, epochs)
        if path:
            lines.append(f"Biểu đồ đã lưu: {path}  (mở trong VS Code, ảnh tự cập nhật)")
    lines.append("-" * width)
    lines.append("Lưu ý: các con số trên đo trên dữ liệu train, cho biết model có đang học không. Chất lượng thật được chấm")
    lines.append("tự động trên các scene kiểm tra sau khi train xong.   Ctrl+C: thoát màn hình theo dõi (train vẫn chạy).")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--interval", type=float, default=15.0, help="giây giữa hai lần làm mới")
    p.add_argument("--plot", action="store_true", help="ghi thêm loss_curve.png")
    p.add_argument("--once", action="store_true", help="in một lần rồi thoát")
    args = p.parse_args()
    try:
        while True:
            text = render(args.run_dir, args.plot)
            if args.once:
                print(text)
                return 0
            sys.stdout.write("\033[2J\033[H" + text + "\n")
            sys.stdout.flush()
            progress = read_json(args.run_dir / "progress.json")
            if progress and progress["status"] in ("finished", "failed", "stopped"):
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nĐã thoát màn hình theo dõi. Việc train vẫn tiếp tục chạy nền.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
