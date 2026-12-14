"""테스트 이미지 20장의 문서 검출 성공률을 측정한다.

사용법:
    python evaluate.py

성공 기준 (Subject 4장-7: 4개의 꼭짓점이 올바르게 검출되어 문서가 반듯하게 변환됨):
    검출한 꼭짓점 4개가 모두 정답 꼭짓점(data/corners.csv)에서
    이미지 대각선 길이의 3% 이내에 있으면 성공이다.
    정답이 없는 이미지(문서가 프레임 밖으로 잘림, 여러 문서)는 꼭짓점 4개를
    올바르게 찾을 수 없으므로 실패로 센다.

outputs/eval/ 에 다음을 만든다.
    results.csv      고정 파라미터(앱 기본값)로 본 이미지별 판정
    summary.csv      조건별(group, 조명, 각도, 배경) 성공률
    sweep.csv        파라미터 조합 30개 × 이미지 20장의 성공 여부
    sweep.png        sweep.csv를 그린 격자
    rules.csv        엣지 팽창 규칙을 더했을 때의 조합별 성공 수
    contours.jpg     20장의 검출 결과(빨강)와 정답(초록)
    scans.jpg        고정 파라미터에서 검출된 이미지의 스캔 결과
"""

import csv
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scanner

IMAGE_DIR = os.path.join("data", "images")
CONDITIONS = os.path.join("data", "conditions.csv")
CORNERS = os.path.join("data", "corners.csv")
OUT_DIR = os.path.join("outputs", "eval")

DEFAULT = (7, 50, 150)  # 앱 트랙바 기본값 (Subject 8장 예시)
TOLERANCE = 0.03  # 허용 오차: 이미지 대각선의 3%
KSIZES = (3, 5, 7, 9, 11, 15)
CANNY = ((10, 30), (25, 75), (50, 150), (75, 200), (100, 250))
DILATIONS = (0, 3, 5)  # 엣지 팽창 커널 크기, 0은 팽창 없음


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with open(os.path.join(OUT_DIR, name), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ground_truth(row):
    """corners.csv의 한 행을 (4, 2) 배열로 바꾼다. 정답이 없으면 None."""
    if row["status"] != "ok":
        return None
    keys = ("tl", "tr", "br", "bl")
    return np.array([[float(row[k + "_x"]), float(row[k + "_y"])] for k in keys])


def corner_error(pred, truth):
    """검출 꼭짓점과 정답 꼭짓점 사이 거리 중 가장 큰 값(px).

    둘 다 시계 방향이지만 시작점이 다를 수 있다(45도 부근에서는 어느 점이
    "왼쪽 위"인지 애매하다). 그래서 시작점을 4가지로 돌려 보고 가장 잘 맞는
    경우의 최대 거리를 쓴다.
    """
    return min(np.linalg.norm(np.roll(pred, -k, axis=0) - truth, axis=1).max()
               for k in range(4))


def judge(corners, truth_row, shape):
    """한 이미지의 판정 결과 dict를 돌려준다."""
    h, w = shape[:2]
    tolerance = TOLERANCE * np.hypot(w, h)
    truth = ground_truth(truth_row)
    result = {"detected": corners is not None, "success": False,
              "max_error_px": "", "tolerance_px": round(tolerance, 1)}

    if truth is None:
        reason = {"out_of_frame": "문서가 프레임 밖", "multiple": "여러 문서"}[truth_row["status"]]
    elif corners is None:
        reason = "미검출"
    else:
        error = corner_error(corners, truth)
        result["max_error_px"] = round(float(error), 1)
        result["success"] = bool(error <= tolerance)
        reason = "성공" if result["success"] else "다른 사각형을 검출"
    result["reason"] = reason
    return result


def detect(img, ksize, low, high, dilation=0):
    """scan()과 같은 순서로 꼭짓점만 구한다. dilation > 0이면 윤곽선 찾기 전에 엣지를 팽창한다.

    팽창은 scanner에 넣지 않은 실험용 추가 규칙이다(보고서 4: 규칙을 추가하면 해결되는가).
    """
    edges = scanner.detect_edges(scanner.preprocess(img, ksize), low, high)
    if dilation:
        edges = cv2.dilate(edges, np.ones((dilation, dilation), np.uint8))
    corners = scanner.find_document(edges)
    return None if corners is None else scanner.order_points(corners)


def evaluate_default(images, conditions, truths):
    """앱 기본값으로 20장을 판정해 results.csv에 저장하고 행 리스트를 돌려준다."""
    rows = []
    for cond in conditions:
        name = cond["file"]
        stages = scanner.scan(images[name], *DEFAULT)
        verdict = judge(stages["corners"], truths[name], images[name].shape)
        rows.append({"file": name, "case": cond["case"], "group": cond["group"],
                     "lighting": cond["lighting"], "angle": cond["angle"],
                     "background": cond["background"], **verdict})
    write_csv("results.csv", rows)
    return rows


def summarize(rows):
    """조건 축(group, 조명, 각도, 배경)마다 값별 성공률을 summary.csv로 저장한다."""
    summary = []
    for axis in ("case", "group", "lighting", "angle", "background"):
        values = list(dict.fromkeys(r[axis] for r in rows))  # 처음 나온 순서대로, 중복 없이
        for value in values:
            part = [r for r in rows if r[axis] == value]
            success = sum(r["success"] for r in part)
            summary.append({"axis": axis, "value": value, "tests": len(part),
                            "success": success, "fail": len(part) - success,
                            "rate_pct": round(100 * success / len(part))})
    success = sum(r["success"] for r in rows)
    summary.append({"axis": "total", "value": "전체", "tests": len(rows), "success": success,
                    "fail": len(rows) - success, "rate_pct": round(100 * success / len(rows))})
    write_csv("summary.csv", summary)
    return summary


def sweep(images, truths, dilation=0):
    """파라미터 조합마다 이미지별 성공 여부를 구한다. {(k, low, high): {file: bool}}"""
    table = {}
    for ksize in KSIZES:
        for low, high in CANNY:
            table[(ksize, low, high)] = {
                name: judge(detect(img, ksize, low, high, dilation), truths[name], img.shape)["success"]
                for name, img in images.items()}
    return table


def save_sweep(table, names):
    rows = []
    for (ksize, low, high), result in table.items():
        rows.append({"ksize": ksize, "low": low, "high": high,
                     **{n[:2]: int(result[n]) for n in names},
                     "total": sum(result.values())})
    write_csv("sweep.csv", rows)

    grid = np.array([[int(table[c][n]) for n in names] for c in table])
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(grid, cmap="Greens", vmin=0, vmax=1.3, aspect="auto")
    ax.set_xticks(range(len(names)), [n[:2] for n in names])
    ax.set_yticks(range(len(table)),
                  [f"k={k} canny={lo}/{hi} ({sum(table[(k, lo, hi)].values())})"
                   for k, lo, hi in table])
    ax.set_xlabel("image")
    ax.set_ylabel("parameters (successes out of 20)")
    ax.set_title("Detection success per parameter combination (green = success)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j]:
                ax.text(j, i, "O", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sweep.png"), dpi=90)
    plt.close(fig)


def save_rules(images, truths, base_table):
    """팽창 규칙(3×3, 5×5)을 더했을 때 조합별 성공 수와 최고 기록을 rules.csv로 저장한다."""
    tables = {0: base_table}
    for d in DILATIONS[1:]:
        tables[d] = sweep(images, truths, dilation=d)
    rows = []
    for combo in base_table:
        row = {"ksize": combo[0], "low": combo[1], "high": combo[2]}
        for d, table in tables.items():
            row[f"dilate_{d}"] = sum(table[combo].values())
        rows.append(row)
    write_csv("rules.csv", rows)
    return tables


def save_contact_sheets(images, conditions, truths, results):
    """검출 결과(빨강)와 정답(초록)을 그린 20장, 검출된 이미지의 스캔 결과를 저장한다."""
    tiles, scans = [], []
    for cond, res in zip(conditions, results):
        name = cond["file"]
        stages = scanner.scan(images[name], *DEFAULT)
        canvas = stages["contours"]
        truth = ground_truth(truths[name])
        if truth is not None:
            cv2.polylines(canvas, [np.round(truth).astype(np.int32).reshape(-1, 1, 2)],
                          True, (0, 200, 0), max(2, canvas.shape[1] // 250))
        tiles.append(_tile(canvas, name[:2], res))
        if stages["result"] is not None:
            scan_img = cv2.cvtColor(stages["result"], cv2.COLOR_GRAY2BGR)
            scans.append(_tile(scan_img, name[:2], res))

    cv2.imwrite(os.path.join(OUT_DIR, "contours.jpg"), _grid(tiles, 5))
    if scans:
        cv2.imwrite(os.path.join(OUT_DIR, "scans.jpg"), _grid(scans, len(scans)))


def _tile(img, label, res, size=360):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    tile = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    tile = cv2.copyMakeBorder(tile, 0, size - tile.shape[0], 0, size - tile.shape[1],
                              cv2.BORDER_CONSTANT, value=(40, 40, 40))
    mark = "O" if res["success"] else "X"
    color = (0, 160, 0) if res["success"] else (0, 0, 230)
    cv2.putText(tile, f"{label} {mark}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    return tile


def _grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    conditions = read_csv(CONDITIONS)
    truths = {r["file"]: r for r in read_csv(CORNERS)}
    images = {c["file"]: scanner.load_image(os.path.join(IMAGE_DIR, c["file"])) for c in conditions}
    names = [c["file"] for c in conditions]

    results = evaluate_default(images, conditions, truths)
    summary = summarize(results)
    base = sweep(images, truths)
    save_sweep(base, names)
    tables = save_rules(images, truths, base)
    save_contact_sheets(images, conditions, truths, results)

    print(f"기본값 k={DEFAULT[0]}, canny={DEFAULT[1]}/{DEFAULT[2]}, 허용 오차 대각선의 {TOLERANCE:.0%}")
    for r in results:
        print(f"  {r['file']} {r['group']:<10} detected={int(r['detected'])} "
              f"success={int(r['success'])} err={r['max_error_px']!s:>6} {r['reason']}")
    print("조건별 성공률")
    for s in summary:
        print(f"  {s['axis']:<10} {s['value']:<12} {s['success']}/{s['tests']} ({s['rate_pct']}%)")
    print("파라미터 조합별 성공 수 (팽창 없음 / 3x3 / 5x5)")
    for combo in base:
        counts = [sum(tables[d][combo].values()) for d in DILATIONS]
        print(f"  k={combo[0]:>2} canny={combo[1]:>3}/{combo[2]:<3} {counts}")
    for d in DILATIONS:
        best = max(tables[d], key=lambda c: sum(tables[d][c].values()))
        print(f"  팽창 {d}: 최고 {sum(tables[d][best].values())}/20 at {best}")
    any_success = sorted({n for d in DILATIONS for t in tables[d].values() for n, ok in t.items() if ok})
    print("어느 조합(팽창 포함)에서든 한 번이라도 성공한 이미지:", [n[:2] for n in any_success])


if __name__ == "__main__":
    main()
