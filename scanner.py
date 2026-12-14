"""문서 스캐너의 처리 함수 모음.

화면(창, 트랙바)은 다루지 않는다. app.py와 이후의 평가 스크립트가
같은 scan()을 호출해 같은 결과를 얻도록 처리만 여기에 둔다.

처리 흐름:
    원본 → preprocess → detect_edges → find_document
         → order_points → warp → binarize
"""

import cv2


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

    thickness = max(2, img.shape[1] // 200)  # 큰 사진을 줄여 보여도 선이 보이게
    cv2.polylines(canvas, [corners.reshape(-1, 1, 2)], True, (0, 0, 255), thickness)
    for x, y in corners:
        cv2.circle(canvas, (int(x), int(y)), thickness * 3, (0, 0, 255), -1)
    return canvas


def order_points(corners):
    """꼭짓점 4개를 좌상-우상-우하-좌하 순서로 정렬한다."""
    # 임시 구현: 입력 순서를 그대로 돌려준다.
    return corners


def warp(img, corners):
    """정렬된 꼭짓점 4개 안쪽을 반듯한 직사각형으로 펴낸다."""
    # 임시 구현: 입력을 그대로 돌려준다.
    return img


def binarize(warped):
    """펴낸 문서를 스캔본처럼 흑백으로 정리한다."""
    # 임시 구현: 입력을 그대로 돌려준다.
    return warped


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
