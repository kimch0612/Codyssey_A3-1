# A3-1 학습 노트

이 문서는 구현된 코드를 **내 말로 설명할 수 있게 하기 위한 노트**다. 구현이 끝난 단위마다 현재 소스 기준으로 추가한다.

- 근거 문서: `Docs/Subject.txt` (Evaluate.txt 없음)
- 보너스 과제는 제외한다.
- 코드 위치는 함수 이름으로 가리킨다.

---

## 뼈대: 앱 흐름과 함수 껍데기

근거: Subject 2장-1, 4장-3 / CHECK `뼈대` 단위

### 무엇을 하는 코드인가

`python app.py <이미지 경로>`로 실행하면 처리 과정을 창 5개로 보여 주고, 트랙바 값이 바뀔 때마다 처리를 다시 한다. 이 단위에서는 **흐름만 완성**했고, 처리 함수의 본문은 임시 구현이다.

파일은 두 개로 나뉜다.

| 파일 | 책임 | 화면을 다루는가 |
|---|---|---|
| `scanner.py` | 이미지를 받아 단계별 결과를 계산 | 아니다 |
| `app.py` | 경로 입력, 창·트랙바, 반복 루프 | 그렇다 |

호출 흐름:

```
app.main(argv)
  ├─ scanner.load_image(path)            # 실패 → 메시지, 종료코드 1
  ├─ create_windows(view_height)         # 창 5개 + 트랙바 창
  └─ 반복
       params = read_trackbars()         # (블러 커널, Canny low, Canny high)
       값이 바뀌었으면 show(scanner.scan(img, *params))
       cv2.waitKey(50)                   # 키 입력 대기 + 창 그리기
       'q' / ESC / 트랙바 창 닫힘 → 종료

scanner.scan(img, ksize, low, high)
  preprocess → detect_edges → find_document
  → (꼭짓점을 찾았으면) order_points → warp → binarize
```

`scan()`이 돌려주는 dict:

| 키 | 내용 | 창 |
|---|---|---|
| `original` | 원본 | 1 Original |
| `preprocessed` | 전처리 결과 | 2 Preprocessed |
| `edges` | 엣지 이미지 | 3 Edges |
| `contours` | 원본 위에 검출 사각형을 그린 것 | 4 Contours |
| `corners` | 정렬된 꼭짓점 (4, 2), 미검출이면 `None` | (창 없음) |
| `result` | 최종 스캔본, 미검출이면 `None` | 5 Result |

### 실제 값으로 따라가기

`python app.py data/images/11.png`, 트랙바 기본값 (7, 50, 150)일 때:

| 단계 | 값 |
|---|---|
| `load_image` | `img.shape == (1086, 1448, 3)`, dtype `uint8`. (H, W, C) 순서라 세로 1086, 가로 1448, 채널 3(B, G, R) |
| 표시 높이 | `view_height = round(1086 * 480 / 1448) = 360`. 창 하나를 480×360으로 줄여 보여 준다 |
| `preprocess` (임시) | 입력 그대로 → `(1086, 1448, 3)` |
| `detect_edges` (임시) | 검은 이미지 → `(1086, 1448)`. 채널이 없는 2차원 배열이다 |
| `find_document` (임시) | `None` → `order_points`, `warp`, `binarize`는 호출되지 않는다 |
| `contours` | 원본 복사본 `(1086, 1448, 3)` |
| `result` | `None` → 5번 창에는 회색 화면과 "Document not found" |

### 경계 케이스

| 입력 | 동작 | 위치 |
|---|---|---|
| 인자 없음 | "사용법: python app.py <이미지 경로>", 종료코드 1 | `main` |
| 없는 경로 | "이미지를 읽을 수 없습니다: …", 종료코드 1 | `load_image`가 `FileNotFoundError`를 내고 `main`이 잡는다 |
| 문서 미검출 | `corners`, `result`가 `None`, 5번 창은 안내 화면 | `scan`, `show` |

`cv2.imread`는 파일을 못 읽어도 **예외를 내지 않고 `None`을 돌려준다**. 그냥 두면 한참 뒤 `img.shape`에서 엉뚱한 에러가 나므로, `load_image`에서 바로 예외로 바꿨다. (없는 경로를 주면 OpenCV가 자체 경고 `[ WARN ] … can't open/read file`도 함께 출력한다.)

### 헷갈리기 쉬운 구분과 설계 이유

- **처리와 화면을 나눈 이유** (내 설계 선택): 앱(트랙바로 조절)과 이후의 평가 스크립트(20장을 고정 파라미터로 실행)가 같은 `scan()`을 쓴다. 그래서 앱에서 본 결과와 보고서의 성공률이 같은 코드에서 나온다.
- **표시용 축소 vs 원본**: `fit()`은 보여 줄 때만 480px로 줄인다. `scan()`은 항상 원본 크기로 처리한다. 화면 크기 때문에 처리 결과가 달라지지 않게 하기 위함이다.
- **값이 바뀐 때만 다시 처리**: 루프는 50ms마다 돌지만 `params != last`일 때만 `scan()`을 부른다. 트랙바를 안 만지면 같은 계산을 반복하지 않는다.
- **`cv2.waitKey`의 역할**: 키 입력을 기다리는 것뿐 아니라 OpenCV가 창을 실제로 그리는 시점이기도 하다. 이 호출이 없으면 `imshow`를 해도 창이 갱신되지 않는다.
- **임시 구현이 예외를 내지 않는 이유** (내 설계 선택): 탑다운으로 진행하므로 껍데기 상태에서도 앱이 실행되어야 한다. 단위를 하나 채울 때마다 해당 창이 실제 결과로 바뀐다.

### 복잡도

`scan()` 한 번은 이미지 픽셀 수 N = H × W에 비례한다(이후 단위의 블러, 엣지 등이 모두 픽셀을 한 번씩 훑는다). 루프 자체는 트랙바 값이 바뀔 때만 `scan()`을 부르므로, 가만히 있을 때의 비용은 트랙바 값 3개를 읽는 것뿐이다.

### 스스로 설명해 보기

1. `img.shape`가 `(1086, 1448, 3)`이다. 각 숫자는 무엇이고, 엣지 이미지는 왜 2차원인가?
2. `scanner.py`에는 왜 `imshow`가 하나도 없는가?
3. 트랙바를 움직이면 어떤 함수들이 어떤 순서로 호출되는가?
4. 문서를 못 찾으면 어디서 무엇이 `None`이 되고, 화면에는 어떻게 나타나는가?
5. `cv2.imread`가 실패하면 어떻게 되고, 왜 `load_image`에서 예외로 바꿨는가?
