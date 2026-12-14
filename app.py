"""문서 스캐너 애플리케이션.

사용법:
    python app.py <이미지 경로>

처리 과정을 단계별 창 5개로 보여 주고, 트랙바로 블러 커널 크기와
Canny 임계값을 바꾸면 그 값으로 다시 처리한다. 'q' 또는 ESC로 종료한다.
"""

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
    """표시용으로 image를 (width, height) 크기로 줄인다. 원본 배열은 바꾸지 않는다."""
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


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
    while True:
        params = read_trackbars()
        if params != last:  # 값이 바뀐 때만 다시 처리한다
            show(scanner.scan(img, *params), view_height)
            last = params

        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(CONTROL, cv2.WND_PROP_VISIBLE) < 1:
            break  # 트랙바 창을 닫아도 종료한다

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
