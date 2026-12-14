"""문서 스캐너 애플리케이션.

사용법:
    python app.py <이미지 경로>

처리 과정을 단계별 창 5개로 보여 주고, 트랙바로 블러 커널 크기와
Canny 임계값을 바꾸면 그 값으로 다시 처리한다.
's'를 누르면 현재 스캔 결과를 outputs/scans/scanned_<이미지 이름>.png로 저장하고,
'q' 또는 ESC로 종료한다.
"""

import os
import sys

import cv2
import numpy as np

import scanner

WINDOWS = ["1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"]
CONTROL = "Trackbar Panel"

# 트랙바 이름, 기본값, 최솟값, 최댓값 (기본값은 Subject 8장 실행 화면 예시)
TRACKBARS = [
    ("Blur Kernel", 7, 1, 31),
    ("Canny Low", 50, 0, 255),
    ("Canny High", 150, 0, 255),
]

VIEW_WIDTH = 480  # 창 하나에 표시할 너비(px). 원본은 1000px이 넘어 화면에 다 안 들어간다.
VIEW_GAP = 40     # 창 사이 간격(px), 창 제목 표시줄 높이를 고려한 값
SAVE_DIR = os.path.join("outputs", "scans")


def create_windows(view_height):
    """단계별 창 5개를 3열 격자로, 그 아래에 트랙바 창을 배치한다."""
    for i, name in enumerate(WINDOWS):
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        row, col = divmod(i, 3)
        cv2.moveWindow(name, col * (VIEW_WIDTH + 10), row * (view_height + VIEW_GAP))

    cv2.namedWindow(CONTROL, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(CONTROL, 2 * (VIEW_WIDTH + 10), view_height + VIEW_GAP)
    for name, value, low, high in TRACKBARS:
        cv2.createTrackbar(name, CONTROL, value, high, lambda _: None)
        cv2.setTrackbarMin(name, CONTROL, low)


def read_trackbars():
    """트랙바의 현재 값을 (블러 커널, Canny low, Canny high)로 읽는다."""
    return tuple(cv2.getTrackbarPos(name, CONTROL) for name, *_ in TRACKBARS)


def fit(image, width, height):
    """표시용으로 image를 비율을 유지한 채 (width, height) 칸 안에 들어가게 줄인다.

    결과 창의 스캔본(800×1131, 세로)은 원본 사진과 비율이 달라서,
    칸 크기에 억지로 맞추면 화면에서 찌그러져 보인다. 원본 배열은 바꾸지 않는다.
    """
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def placeholder(width, height, text):
    """결과가 없을 때 보여 줄 회색 화면."""
    canvas = np.full((height, width, 3), 80, dtype=np.uint8)
    cv2.putText(canvas, text, (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    return canvas


def show(stages, view_height):
    """scan() 결과를 단계별 창에 표시한다."""
    images = [stages["original"], stages["preprocessed"], stages["edges"],
              stages["contours"], stages["result"]]
    for name, image in zip(WINDOWS, images):
        if image is None:
            image = placeholder(VIEW_WIDTH, view_height, "Document not found")
        cv2.imshow(name, fit(image, VIEW_WIDTH, view_height))


def save_result(result, image_path):
    """스캔 결과를 SAVE_DIR/scanned_<이미지 이름>.png로 저장하고 경로를 돌려준다.

    미검출이라 결과가 없으면 저장하지 않고 None을 돌려준다.
    """
    if result is None:
        return None
    os.makedirs(SAVE_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    path = os.path.join(SAVE_DIR, f"scanned_{stem}.png")
    cv2.imwrite(path, result)
    return path


def main(argv):
    if len(argv) != 2:
        print("사용법: python app.py <이미지 경로>")
        return 1

    try:
        img = scanner.load_image(argv[1])
    except FileNotFoundError as e:
        print(e)
        return 1

    h, w = img.shape[:2]
    view_height = round(h * VIEW_WIDTH / w)
    create_windows(view_height)

    last = None
    stages = None
    while True:
        params = read_trackbars()
        if params != last:  # 값이 바뀐 때만 다시 처리한다
            stages = scanner.scan(img, *params)
            show(stages, view_height)
            last = params

        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            path = save_result(stages["result"], argv[1])
            print(f"저장했습니다: {path}" if path else "문서를 찾지 못해 저장할 결과가 없습니다.")
        if cv2.getWindowProperty(CONTROL, cv2.WND_PROP_VISIBLE) < 1:
            break  # 트랙바 창을 닫아도 종료한다

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
