from pathlib import Path
R=Path(__file__).resolve().parents[2]
p=R/'output/overleaf/monosemanticity_notes/main.tex';s=p.read_text(encoding='utf8')
a=s.index(r'\section{Separately trained visual encoders at matched concept frequencies}');b=s.index(r'\section{References}',a)
block=s[a:b];s=s[:a]+s[b:];s=s.replace(r'\appendix',block+'\n'+r'\appendix',1);p.write_text(s,encoding='utf8')
for p in [R/'research_notes/volume2.tex',R/'output/overleaf/monosemanticity_notes/main.tex']:
    s=p.read_text(encoding='utf8').replace('$p_{\\rm train}=.10,.20,.35,.50,.65,.80$',r'$p_{\rm train}\in\{.10,.20,.35,$ $ .50,.65,.80\}$')
    p.write_text(s,encoding='utf8')
