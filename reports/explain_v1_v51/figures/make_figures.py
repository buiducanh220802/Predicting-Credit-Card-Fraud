"""Reproducible charts from saved repo facts, using installed NumPy/Pillow only.
Run collect_full_facts.py first to re-read source CSV/OOF arrays. No model fitting.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FACTS = HERE.parent / "_evidence/full/facts.json"
f = json.loads(FACTS.read_text(encoding="utf-8"))
FONT = Path("C:/Windows/Fonts/arial.ttf")
BOLD = Path("C:/Windows/Fonts/arialbd.ttf")


def font(size, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), size)


def canvas(title, subtitle, size=(1800, 1150)):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    d.text((65, 40), title, font=font(39, True), fill="#152B43")
    d.text((65, 103), subtitle, font=font(23), fill="#526477")
    return im, d


def save(im, name):
    im.save(HERE / name, dpi=(180, 180))


# Separate panels deliberately prevent treating CV and public as matched samples.
im,d = canvas("V1 → V3 → V5.1: kết quả được ghi nhận", "CV và public là hai scope khác nhau; ô trống không phải AUC bằng 0.")
names = ["V1", "V3", "V5.1"]
sets = [[f["V3_summary"]["v1_ens_oof_auc"], f["V3_summary"]["final_oof_auc"], None],
        [f["public_scores_recorded_not_recomputed"][k] for k in ("V1", "V3", "V51")]]
for panel,(title,values) in enumerate(zip(["OOF legacy (cùng 5-fold)", "Public LB đã báo"], sets)):
    x0=100+panel*850; y0=850; width=675; height=570; lo=.9504; hi=.9514
    d.text((x0,195),title,font=font(29,True),fill="#152B43")
    for v in np.linspace(lo,hi,6):
        y=y0-(v-lo)/(hi-lo)*height
        d.line((x0,y,x0+width,y),fill="#D9E1E9",width=2)
        d.text((x0-20,y-29),f"{v:.4f}",font=font(18),fill="#526477")
    for i,(name,v) in enumerate(zip(names,values)):
        x=x0+125+i*205
        if v is None:
            d.text((x-62,575),"Chưa có",font=font(25,True),fill="#7A4F27")
            d.text((x-85,618),"OOF riêng",font=font(23),fill="#7A4F27")
        else:
            y=y0-(v-lo)/(hi-lo)*height
            d.line((x,y0,x,y),fill="#B1CDD2",width=12)
            d.ellipse((x-13,y-13,x+13,y+13),fill="#087E8B")
            d.text((x-79,y-53),f"{v:.8f}",font=font(23,True),fill="#152B43")
        d.text((x-37,y0+30),name,font=font(28),fill="#152B43")
d.text((65,970),"Trục AUC được phóng to (0.9504–0.9514). Không suy ra significance từ khoảng cách điểm.",font=font(23),fill="#526477")
d.text((65,1015),"Nguồn: V3 final_ensemble_summary.json; README V1/V3; V6 notebook cell 0 ghi public V5.1.",font=font(21),fill="#526477")
save(im,"01_cv_public.png")

members=f["V3_manifest"]["members"]
short=[m.split("_")[0] for m in members]
weights=[f["V3_manifest"]["mean_weights"][m]*100 for m in members]
im,d=canvas("Trọng số ensemble V3 sau chuẩn hóa logit", "Mean của các meta folds; đây không phải feature importance hay ablation AUC.")
left=240; top=230; scale=66
for i,(name,w) in enumerate(zip(short,weights)):
    y=top+i*70
    d.text((110,y),name,font=font(27,True),fill="#152B43")
    d.rectangle((left,y,left+w*scale,y+37),fill="#087E8B")
    d.text((left+w*scale+18,y),f"{w:.2f}%",font=font(26),fill="#152B43")
d.text((65,1000),"B5/B6 chia sẻ seed; A3 còn cung cấp offset. Weight thấp không đồng nghĩa ít đóng góp.",font=font(23),fill="#526477")
d.text((65,1045),"Nguồn: research_v3.zip::research_v3/checkpoints/v3_final_artifacts/v3_manifest.json.",font=font(21),fill="#526477")
save(im,"02_v3_weights.png")

im,d=canvas("Tương quan thứ hạng OOF của các thành viên V3", "Spearman tính lại từ OOF NPY gốc; không phải tương quan nhãn hay bằng chứng tăng AUC.",size=(1800,1450))
corr=np.asarray(f["V3_OOF_correlation_recomputed"])
x0=220;y0=260; side=95
for i,n in enumerate(short):
    d.text((x0+i*side+25,y0-52),n,font=font(23,True),fill="#152B43")
    d.text((x0-68,y0+i*side+32),n,font=font(23,True),fill="#152B43")
for i in range(10):
    for j in range(10):
        value=float(corr[i,j]); t=float(np.clip((value-.96)/.04,0,1))
        color=tuple(int(a+(b-a)*t) for a,b in zip((233,243,247),(12,84,117)))
        box=(x0+j*side,y0+i*side,x0+(j+1)*side-2,y0+(i+1)*side-2)
        d.rectangle(box,fill=color)
        d.text((box[0]+10,box[1]+35),f"{value:.3f}",font=font(20),fill="white" if t>.5 else "#152B43")
for i in range(300):
    t=i/299; color=tuple(int(a+(b-a)*t) for a,b in zip((233,243,247),(12,84,117)))
    d.line((1350,400+i,1440,400+i),fill=color,width=2)
d.text((1465,390),"0.960",font=font(23),fill="#152B43")
d.text((1465,680),"1.000",font=font(23),fill="#152B43")
d.text((65,1280),"Màu dùng miền 0.960–1.000 để nhìn khác biệt nhỏ; tất cả cặp vẫn tương quan rất cao.",font=font(23),fill="#526477")
d.text((65,1325),"Nguồn: 10 array *_oof.npy theo manifest V3; facts.json ghi sai số đối chiếu matrix đã lưu.",font=font(21),fill="#526477")
save(im,"03_v3_oof_correlation.png")

im,d=canvas("V1 và V3: AUC từng fold trong hồ sơ", "Cùng giao thức 5-fold seed 42; biểu đồ mô tả kết quả đã fit, không là CI toàn pipeline.")
a=np.asarray(f["V3_summary"]["v1_folds"]); b=np.asarray(f["V3_summary"]["win_folds"])
left=170;right=1600;top=250;bottom=850;lo=.944;hi=.958
for v in np.linspace(lo,hi,8):
    y=bottom-(v-lo)/(hi-lo)*(bottom-top)
    d.line((left,y,right,y),fill="#D9E1E9",width=2)
    d.text((65,y-14),f"{v:.3f}",font=font(21),fill="#526477")
for values,color,label in [(a,"#788DA3","V1"),(b,"#087E8B","V3")]:
    pts=[]
    for i,v in enumerate(values):
        x=left+i*(right-left)/4;y=bottom-(v-lo)/(hi-lo)*(bottom-top);pts.append((x,y))
        d.ellipse((x-10,y-10,x+10,y+10),fill=color)
    d.line(pts,fill=color,width=4)
    d.text((1250,160 if label=="V1" else 200),label,font=font(27,True),fill=color)
for i,delta in enumerate((b-a)*1e6):
    x=left+i*(right-left)/4
    d.text((x-32,890),f"Fold {i}",font=font(24),fill="#152B43")
    d.text((x-60,935),f"+{delta:.1f} ppm",font=font(22),fill="#087E8B")
d.text((65,1030),"Nguồn: research_v3/final_ensemble_summary.json: v1_folds và win_folds. 1 ppm = 10^-6 AUC.",font=font(22),fill="#526477")
save(im,"04_v1_v3_folds.png")
print("Saved four PNG figures to",HERE)
