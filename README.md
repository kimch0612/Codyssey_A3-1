# 문서 스캐너 (A3-1)

휴대폰으로 비스듬히 찍은 문서 사진에서 문서를 찾아 반듯하게 펴고, 스캔본처럼 흑백으로 정리하는 규칙 기반 문서 스캐너다. OpenCV와 NumPy로 구현했고, 표준 테스트 이미지 20장으로 성공률을 재서 규칙 기반 방식의 한계를 분석했다.

- 분석 보고서: [REPORT.md](REPORT.md)
- 결과 요약: 20장 중 4장 성공(20%). 균일한 조명 + 정면 + 단순 배경인 사진만 성공했다. 30개 파라미터 조합으로도 최고 4장이고, 엣지 팽창 규칙을 더해도 최고 6장이다.

## 처리 흐름

```
원본 → Grayscale → 가우시안 블러 → Canny 엣지 → 닫힌 윤곽선 찾기
→ 면적 10% 미만 제거 → approxPolyDP로 꼭짓점 4개 → 꼭짓점 정렬(좌상-우상-우하-좌하)
→ 투시 변환(800×1131) → 적응형 이진화 → 저장
```

## 파일 구성

| 파일 | 내용 |
|---|---|
| `scanner.py` | 처리 함수 모음(화면 없음). `scan()`이 전체 흐름을 실행하고 단계별 결과를 돌려준다 |
| `app.py` | 스캐너 앱. 단계별 창 5개 + 트랙바 |
| `eda.py` | 테스트 이미지 밝기 분포 분석 → `outputs/eda/` |
| `evaluate.py` | 20장 성공률, 파라미터 조합·규칙 비교 → `outputs/eval/` |
| `prepare_data.py` | 테스트셋 zip을 `data/images/01.png`~`20.png`로 풀기 |
| `data/conditions.csv` | 이미지별 촬영 조건(조명, 각도, 배경, 태그)과 원래 파일 이름 |
| `data/corners.csv` | 이미지별 정답 꼭짓점(종이 실제 모서리) |
| `REPORT.md` | 분석 보고서 |

## 실행 환경

- Python 3.8 이상 (개발: Python 3.14.6, macOS)
- opencv-python, numpy, matplotlib (`requirements.txt`)
- 앱의 창과 트랙바는 데스크톱 환경에서 동작한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 데이터 준비

표준 테스트셋은 용량(48MB) 때문에 레포에 넣지 않았다. 내려받아 번호 이름으로 푼다.

```bash
curl -L -o cv19_test_images.zip https://download.codyssey.kr/cv19_test_images.zip
python prepare_data.py cv19_test_images.zip    # → data/images/01.png ~ 20.png
```

zip 안의 한글 파일 이름이 그대로 풀면 깨지므로, `prepare_data.py`가 이름을 복원해 `data/conditions.csv`의 `original_name`과 맞춰 저장한다.

## 실행 방법

### 스캐너 앱

```bash
python app.py data/images/05.png
```

| 창 | 내용 |
|---|---|
| 1 Original | 원본 |
| 2 Preprocessed | Grayscale + 블러 |
| 3 Edges | Canny 엣지 |
| 4 Contours | 검출된 문서 사각형(빨강) |
| 5 Result | 투시 변환 + 적응형 이진화 결과, 못 찾으면 "Document not found" |

| 조작 | 동작 |
|---|---|
| 트랙바 Blur Kernel (1~31, 짝수는 +1) | 블러 커널 크기 |
| 트랙바 Canny Low / High (0~255) | Canny 문턱값 |
| `s` | 현재 결과를 `outputs/scans/scanned_<이미지 이름>.png`로 저장 |
| `q` 또는 ESC | 종료 |

### 분석 스크립트

```bash
python eda.py        # 약 3초. outputs/eda/ 에 히스토그램, 통계, 어둡게 만들기 실험
python evaluate.py   # 약 8초. outputs/eval/ 에 판정, 조건별 성공률, 파라미터 조합 비교
```

## 구현 선택

원문이 정하지 않아 직접 정한 것들이다. 자세한 이유는 `Docs/CHECK.md`의 결정 기록에 있다.

| 항목 | 선택 | 이유 |
|---|---|---|
| 꼭짓점 정렬 | 무게중심 기준 각도로 시계 방향 정렬 후, x+y 최소점을 맨 앞으로 | x+y / y−x 방식은 45도 마름모에서 한 점을 두 번 뽑는다 |
| 출력 크기 | 고정 800×1131 (A4 비율) | 원본 비율 자동 보정은 보너스 과제라 하지 않았다 |
| 윤곽선 선택 | 면적 10% 이상, 면적 큰 순서, 근사 허용 오차 둘레의 2% | 문서 안의 표 칸(사진의 5~7%)을 문서로 오인하지 않게 |
| 적응형 이진화 | 가우시안 평균, 주변 21×21, C=10 | 구김 잡티가 사라지는 가장 작은 값 |
| 저장 | `s` 키 | 트랙바를 움직일 때마다 자동 저장하면 같은 파일을 덮어쓴다 |
| 성공 기준 | 꼭짓점 4개가 모두 정답에서 이미지 대각선의 3% 이내 | 원문 기준("4개의 꼭짓점이 올바르게 검출")을 숫자로 정함 |
| 정답 | 종이 실제 모서리. 프레임 밖 8장과 콜라주 1장은 정답 없음(실패) | 인쇄된 테두리(04번)는 문서 모서리가 아니다 |

## 데이터 출처

- 표준 테스트셋: Codyssey 과제 자료 `cv19_test_images.zip` (https://download.codyssey.kr/cv19_test_images.zip)
- 정답 꼭짓점(`data/corners.csv`)과 조건 기록(`data/conditions.csv`)은 이 과제에서 사진을 보고 직접 기록했다.
