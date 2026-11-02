"""Display-only strength mask; raw matrices and all estimates remain untouched."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'boundary_v1';rows=json.loads((O/'results.json').read_text())['geometry']
fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True);cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('lightgray')
for g,ax in zip(rows,np.array(axes).T.ravel()):
    n=np.array(g['column_norms']);keep=n>=.05*n.max();cos=np.ma.array(g['cosines'],mask=~(keep[:,None]&keep[None,:]))
    im=ax.imshow(cos,cmap=cmap,vmin=-1,vmax=1);ax.set(title=f"p={g['p_train']:.2f}, {g['model']}",xticks=range(5),yticks=range(5));ax.set_xticklabels([f'{i}\n{a:.2f}' for i,a in enumerate(n)],fontsize=8)
    ax.set_xlabel('Concept index / fitted column norm');ax.set_ylabel('Concept index')
fig.colorbar(im,ax=axes,label='Fitted direction cosine (not storage strength)');fig.suptitle('Gray = a column below 5% of that model\'s maximum norm; display convention only',fontsize=11)
fig.savefig(O/'fitted_geometry_with_strength_mask.png',dpi=170);plt.close(fig)
