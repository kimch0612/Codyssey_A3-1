"""테스트 이미지 20장의 밝기 분포 탐색(EDA).

사용법:
    python eda.py

outputs/eda/ 에 다음을 만든다.
    brightness_stats.csv  이미지별 밝기 통계와 엣지 픽셀 수
    histograms.png        20장 각각의 밝기 히스토그램
    easy_vs_hard.png      쉬운 케이스 5장 vs 어려운 케이스 15장의 평균 히스토그램
    dark_demo.png         같은 사진을 어둡게 만들 때 분포와 엣지가 어떻게 바뀌는지
"""

import csv
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다
import matplotlib.pyplot as plt
import numpy as np

import scanner

IMAGE_DIR = os.path.join("data", "images")
CONDITIONS = os.path.join("data", "conditions.csv")
OUT_DIR = os.path.join("outputs", "eda")

# 엣지 픽셀 수를 셀 때 쓰는 값: 앱 트랙바 기본값과 같다
KSIZE, LOW, HIGH = 7, 50, 150
DARK = 64  # 이 값 미만을 "어두운 픽셀"로 센다 (0~255의 하위 1/4)
BRIGHT = 192  # 이 값 이상을 "밝은 픽셀"로 센다 (상위 1/4)


def load_conditions():
    """conditions.csv를 읽어 행 dict의 리스트로 돌려준다."""
    with open(CONDITIONS, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def histogram(gray):
    """Grayscale 배열의 밝기 0~255별 픽셀 비율 (256,)을 돌려준다.

    반복문 없이 np.bincount로 값마다 개수를 센 뒤 전체 픽셀 수로 나눈다.
    사진 크기가 달라도 비교할 수 있도록 개수 대신 비율을 쓴다.
    """
    counts = np.bincount(gray.ravel(), minlength=256)
    return counts / gray.size


def brightness_stats(gray):
    """밝기 분포를 숫자 몇 개로 요약한다."""
    p5, p50, p95 = np.percentile(gray, [5, 50, 95])
    return {
        "mean": round(float(gray.mean()), 1),
        "std": round(float(gray.std()), 1),
        "p5": int(p5),
        "median": int(p50),
        "p95": int(p95),
        "dark_ratio": round(float((gray < DARK).mean()), 3),
        "bright_ratio": round(float((gray >= BRIGHT).mean()), 3),
    }


def edge_count(img):
    """앱 기본값(커널 7, Canny 50/150)으로 검출한 엣지 픽셀 수."""
    edges = scanner.detect_edges(scanner.preprocess(img, KSIZE), LOW, HIGH)
    return int((edges > 0).sum())


def gradient_magnitude(gray):
    """블러 후 Sobel로 구한 밝기 변화량(기울기 크기). Canny가 문턱값과 비교하는 값이다."""
    blurred = cv2.GaussianBlur(gray, (KSIZE, KSIZE), 0)
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1)
    return np.hypot(gx, gy)


def save_stats(rows, grays):
    """이미지별 통계를 CSV로 저장하고 행 리스트를 돌려준다."""
    stats = []
    for row in rows:
        gray = grays[row["file"]]
        img = scanner.load_image(os.path.join(IMAGE_DIR, row["file"]))
        stat = {"file": row["file"], "case": row["case"], "group": row["group"],
                **brightness_stats(gray), "edge_pixels": edge_count(img)}
        stats.append(stat)

    with open(os.path.join(OUT_DIR, "brightness_stats.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    return stats


def plot_histograms(rows, grays):
    """20장 각각의 히스토그램을 4×5 격자로 그린다."""
    fig, axes = plt.subplots(4, 5, figsize=(20, 13), sharex=True)
    for ax, row in zip(axes.ravel(), rows):
        gray = grays[row["file"]]
        color = "tab:blue" if row["case"] == "easy" else "tab:red"
        ax.fill_between(np.arange(256), histogram(gray), color=color, alpha=0.6)
        ax.set_title(f"{row['file']} ({row['case']}) mean={gray.mean():.0f} std={gray.std():.0f}",
                     fontsize=10)
        ax.set_xlim(0, 255)
        ax.set_xlabel("brightness (0-255)")
        ax.set_ylabel("pixel ratio")
    fig.suptitle("Brightness histogram per image (blue: easy, red: hard)", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "histograms.png"), dpi=80)
    plt.close(fig)


def plot_easy_vs_hard(rows, grays):
    """쉬운 5장과 어려운 15장의 평균 히스토그램을 겹쳐 그린다."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for case, color in (("easy", "tab:blue"), ("hard", "tab:red")):
        hists = np.array([histogram(grays[r["file"]]) for r in rows if r["case"] == case])
        ax.plot(np.arange(256), hists.mean(axis=0), color=color, linewidth=2,
                label=f"{case} ({len(hists)} images, average)")
    ax.set_title("Average brightness histogram: easy vs hard")
    ax.set_xlabel("brightness (0-255)")
    ax.set_ylabel("pixel ratio")
    ax.set_xlim(0, 255)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "easy_vs_hard.png"), dpi=100)
    plt.close(fig)


def dark_demo(file, factors=(1.0, 0.6, 0.3)):
    """같은 사진의 밝기를 factor배로 줄여 가며 분포, 기울기, 엣지 수를 비교한다.

    밝기를 0.3배로 줄이면 문서(밝음)와 배경(어두움)의 차이도 0.3배가 된다.
    Canny는 기울기를 고정된 문턱값(50, 150)과 비교하므로 엣지가 사라진다.
    돌려주는 값: [(factor, 평균 밝기, 기울기 99백분위, 엣지 픽셀 수), ...]
    """
    img = scanner.load_image(os.path.join(IMAGE_DIR, file))
    results = []
    fig, axes = plt.subplots(2, len(factors), figsize=(5 * len(factors), 8))
    for col, factor in enumerate(factors):
        dark = np.clip(img.astype(np.float64) * factor, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY)
        grad = gradient_magnitude(gray)
        edges = edge_count(dark)
        p99 = float(np.percentile(grad, 99))
        results.append((factor, round(float(gray.mean()), 1), round(p99, 1), edges))

        axes[0, col].fill_between(np.arange(256), histogram(gray), color="tab:gray")
        axes[0, col].set_title(f"x{factor}: brightness (mean={gray.mean():.0f})")
        axes[0, col].set_xlabel("brightness (0-255)")
        axes[0, col].set_ylabel("pixel ratio")
        axes[0, col].set_xlim(0, 255)

        axes[1, col].hist(grad.ravel(), bins=100, range=(0, 600), color="tab:purple", log=True)
        for value, style in ((LOW, ":"), (HIGH, "--")):
            axes[1, col].axvline(value, color="black", linestyle=style,
                                 label=f"Canny {'low' if value == LOW else 'high'}={value}")
        axes[1, col].set_title(f"x{factor}: gradient (edge pixels={edges:,})")
        axes[1, col].set_xlabel("gradient magnitude")
        axes[1, col].set_ylabel("pixel count (log)")
        axes[1, col].legend()
    fig.suptitle(f"Darkening {file}: brightness range shrinks, gradients fall below Canny thresholds")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "dark_demo.png"), dpi=80)
    plt.close(fig)
    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_conditions()
    grays = {r["file"]: cv2.cvtColor(scanner.load_image(os.path.join(IMAGE_DIR, r["file"])),
                                     cv2.COLOR_BGR2GRAY) for r in rows}

    stats = save_stats(rows, grays)
    plot_histograms(rows, grays)
    plot_easy_vs_hard(rows, grays)
    demo = dark_demo("05.png")

    print("file  case  group           mean   std  p5  median p95  dark  bright edges")
    for s in stats:
        print(f"{s['file']} {s['case']:<5} {s['group']:<12} {s['mean']:>6} {s['std']:>5} "
              f"{s['p5']:>3} {s['median']:>6} {s['p95']:>4} {s['dark_ratio']:>5} "
              f"{s['bright_ratio']:>6} {s['edge_pixels']:>6}")
    for case in ("easy", "hard"):
        part = [s for s in stats if s["case"] == case]
        print(f"{case}: mean={np.mean([s['mean'] for s in part]):.1f} "
              f"std={np.mean([s['std'] for s in part]):.1f} "
              f"dark_ratio={np.mean([s['dark_ratio'] for s in part]):.3f}")
    print("dark demo (05.png): factor, mean brightness, gradient p99, edge pixels")
    for row in demo:
        print("  ", row)


if __name__ == "__main__":
    main()
