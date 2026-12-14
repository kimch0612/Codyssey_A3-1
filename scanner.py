"""문서 스캐너의 처리 함수 모음.

화면(창, 트랙바)은 다루지 않는다. app.py와 이후의 평가 스크립트가
같은 scan()을 호출해 같은 결과를 얻도록 처리만 여기에 둔다.

처리 흐름:
    원본 → preprocess → detect_edges → find_document
         → order_points → warp → binarize
"""

import cv2
import numpy as np

# 투시 변환 결과의 고정 크기 (가로, 세로). A4 비율 1:√2.
# 원본 비율에 맞춰 크기를 정하는 것은 보너스 2(종횡비 자동 보정)라서 하지 않는다.
OUTPUT_SIZE = (800, 1131)


def load_image(path):
    """이미지 파일을 BGR 배열 (H, W, 3)로 읽는다.

    cv2.imread는 읽지 못하면 예외 대신 None을 돌려주므로,
    호출하는 쪽이 놓치지 않도록 FileNotFoundError로 바꿔 알린다.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return img


def preprocess(img, ksize):
    """원본 BGR (H, W, 3)을 Grayscale로 바꾸고 가우시안 블러를 적용한다.

    반환은 (H, W) uint8. 문서 경계는 색이 아니라 밝기 차이로 찾으므로
    채널 3개를 밝기 1개로 합친 뒤, 잔무늬가 엣지로 잡히지 않게 흐린다.

    GaussianBlur는 커널 크기가 홀수여야 해서(가운데 칸이 필요) 짝수가
    들어오면 1을 더한다. 그래서 8과 9는 같은 결과가 된다.
    sigma=0이면 OpenCV가 커널 크기에 맞춰 퍼짐 정도를 정한다.
    """
    if ksize % 2 == 0:
        ksize += 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def detect_edges(gray, low, high):
    """블러된 Grayscale (H, W)에서 Canny로 엣지를 검출한다.

    반환은 (H, W) uint8이고 값은 0(엣지 아님) 또는 255(엣지).
    밝기 변화량이 high 이상이면 엣지, low 미만이면 버리고,
    그 사이는 확실한 엣지와 이어진 경우만 남긴다.
    low > high로 들어와도 OpenCV가 두 값을 바꿔 쓴다.
    """
    return cv2.Canny(gray, low, high)


def find_document(edges, min_area_ratio=0.1, epsilon_ratio=0.02):
    """엣지 이미지에서 문서의 꼭짓점 4개를 (4, 2) int 배열로 찾는다.

    1. 엣지에서 닫힌 윤곽선을 모두 찾는다.
    2. 면적이 이미지의 min_area_ratio(기본 10%)보다 작은 것은 노이즈로 버린다.
    3. 남은 것을 면적이 큰 순서로 보며, approxPolyDP로 단순화했을 때
       꼭짓점이 4개가 되는 첫 윤곽선을 문서로 본다.
       단순화 허용 오차는 윤곽선 둘레의 epsilon_ratio(기본 2%)다.

    조건을 만족하는 윤곽선이 없으면 None을 돌려준다.
    꼭짓점 순서는 approxPolyDP가 준 그대로이고, 정렬은 order_points가 한다.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = edges.shape[0] * edges.shape[1] * min_area_ratio

    candidates = [c for c in contours if cv2.contourArea(c) >= min_area]
    candidates.sort(key=cv2.contourArea, reverse=True)

    for contour in candidates:
        epsilon = epsilon_ratio * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) == 4:
            return approx.reshape(4, 2)
    return None


def draw_document(img, corners):
    """원본 복사본 위에 검출된 사각형을 빨간 선으로 그린다.

    corners가 None이면(미검출) 원본 복사본만 돌려준다.
    """
    canvas = img.copy()
    if corners is None:
        return canvas

    pts = np.round(corners).astype(np.int32)  # 정렬 후 좌표는 실수라 정수 픽셀로 바꾼다
    thickness = max(2, img.shape[1] // 200)  # 큰 사진을 줄여 보여도 선이 보이게
    cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, (0, 0, 255), thickness)
    for x, y in pts:
        cv2.circle(canvas, (int(x), int(y)), thickness * 3, (0, 0, 255), -1)
    return canvas


def order_points(corners):
    """꼭짓점 4개를 좌상-우상-우하-좌하 순서의 (4, 2) float32 배열로 정렬한다.

    라이브러리 정렬 함수 없이 기하학적 원리로 정한다(Subject 4장-5, 7장).
    1. 네 점의 무게중심을 구한다.
    2. 무게중심에서 각 점을 바라본 각도를 arctan2로 구해 작은 순서로 놓는다.
       이미지 좌표는 y가 아래로 커지므로, 각도가 커지는 방향이 화면에서 시계 방향이다.
       (왼쪽 -180° → 위 -90° → 오른쪽 0° → 아래 90°)
    3. 시계 방향으로 놓인 네 점 중 x + y가 가장 작은 점(화면 왼쪽 위)이
       맨 앞에 오도록 순서를 돌린다.

    x + y만으로 네 역할을 모두 고르면, 45도 돌아간 문서에서 두 점의 합이
    같아져 한 점이 두 번 뽑힐 수 있다. 각도로 먼저 순서를 정하면 네 점이
    항상 한 번씩, 시계 방향으로 놓인다.
    """
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    start = np.argmin(clockwise.sum(axis=1))
    return np.roll(clockwise, -start, axis=0)


def warp(img, corners, size=OUTPUT_SIZE):
    """정렬된 꼭짓점 4개 안쪽을 size (가로, 세로) 직사각형으로 펴낸다.

    네 꼭짓점을 결과 이미지의 네 모서리에 대응시키는 3×3 투시 변환 행렬을
    getPerspectiveTransform으로 구하고, warpPerspective로 모든 픽셀에 적용한다.
    """
    w, h = size
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(img, matrix, (w, h))


def binarize(warped, block_size=21, c=10):
    """펴낸 문서를 적응형 이진화로 흑백(0 또는 255) 스캔본으로 만든다.

    이미지 전체에 문턱값 하나를 쓰면 그림자 진 부분이 통째로 검게 된다.
    적응형 이진화는 픽셀마다 주변 block_size × block_size 영역의
    가우시안 가중 평균에서 c를 뺀 값을 문턱값으로 쓴다.
    주변보다 c 이상 어두운 픽셀(글씨)만 검게, 나머지는 희게 남는다.
    """
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, c)


def scan(img, ksize, low, high):
    """처리 흐름 전체를 실행하고 단계별 결과를 dict로 돌려준다.

    반환 키:
        original, preprocessed, edges, contours: 각 단계의 이미지
        corners: 정렬된 꼭짓점 (4, 2), 미검출이면 None
        result: 최종 스캔본, 미검출이면 None
    """
    preprocessed = preprocess(img, ksize)
    edges = detect_edges(preprocessed, low, high)
    corners = find_document(edges)

    result = None
    if corners is not None:
        corners = order_points(corners)
        result = binarize(warp(img, corners))

    return {
        "original": img,
        "preprocessed": preprocessed,
        "edges": edges,
        "contours": draw_document(img, corners),
        "corners": corners,
        "result": result,
    }
