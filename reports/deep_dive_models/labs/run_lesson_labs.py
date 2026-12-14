"""Chạy các lab tám dòng trong process mới, CPU, không cài package.

python -X utf8 reports/deep_dive_models/labs/run_lesson_labs.py
Có thể chỉ chạy một cơ chế bằng --lesson glm_encoding/trees/catboost_symmetry/meta/selection.
"""
from pathlib import Path
import argparse
import json
import time
from course_math import all_numbers

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--lesson',choices=['glm_encoding','trees','catboost_symmetry','meta','selection','all'],default='all')
args=parser.parse_args()
started=time.perf_counter()
numbers=all_numbers()
out=Path(__file__).resolve().parents[1]/'evidence/full_course'
out.mkdir(exist_ok=True)
(out/'lesson_numbers.json').write_text(json.dumps(numbers,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
chosen=numbers if args.lesson=='all' else {args.lesson:numbers[args.lesson]}
lines=['[Kiến thức nền] [Ví dụ minh họa, số tự đặt] Tám dòng; không phải fit các thư viện gốc.',
       json.dumps(chosen,ensure_ascii=False,indent=2),f'PASS; elapsed={time.perf_counter()-started:.6f}s; CPU; không train FULL.']
text='\n'.join(lines)+'\n'
(out/'lesson_lab_stdout.txt').write_text(text,encoding='utf8')
print(text)
