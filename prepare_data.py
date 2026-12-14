"""표준 테스트셋 zip을 풀어 data/images/01.png ~ 20.png로 저장한다.

사용법:
    python prepare_data.py <cv19_test_images.zip 경로> [저장 폴더, 기본 data/images]

zip 안의 파일 이름은 한글이고 UTF-8 표시 플래그가 없어 그대로 풀면 깨진다.
그래서 이름을 UTF-8로 다시 읽은 뒤, data/conditions.csv의 original_name과
맞춰 번호 이름으로 저장한다.
"""

import csv
import os
import sys
import unicodedata
import zipfile

CONDITIONS = os.path.join("data", "conditions.csv")


def original_name(info):
    """zip 항목의 원래 파일 이름(확장자 제외, NFC 정규화)을 돌려준다."""
    name = info.filename
    if not info.flag_bits & 0x800:  # UTF-8 플래그가 없으면 zipfile은 cp437로 읽는다
        name = name.encode("cp437").decode("utf-8")
    name = unicodedata.normalize("NFC", os.path.basename(name))
    return os.path.splitext(name)[0]


def main(argv):
    if len(argv) not in (2, 3):
        print("사용법: python prepare_data.py <zip 경로> [저장 폴더]")
        return 1
    out_dir = argv[2] if len(argv) == 3 else os.path.join("data", "images")

    with open(CONDITIONS, encoding="utf-8") as f:
        target = {row["original_name"]: row["file"] for row in csv.DictReader(f)}

    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    with zipfile.ZipFile(argv[1]) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = original_name(info)
            if name not in target:
                print(f"conditions.csv에 없는 파일이라 건너뜀: {name}")
                continue
            with open(os.path.join(out_dir, target[name]), "wb") as f:
                f.write(z.read(info))
            saved += 1

    print(f"{saved}/{len(target)}장 저장: {out_dir}")
    return 0 if saved == len(target) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
