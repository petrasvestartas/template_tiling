import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
E=D['edges']; TR=np.array(D['nodes_traced']); S=np.load('straight.npy'); R=np.load('relax_X_0.npy')
sup=[int(i) for i in D['supports']]; Gr=json.load(open('relax2_groups.json'))['G']
fig,ax=plt.subplots(1,2,figsize=(20,7.5))
for (u,v),g in zip(E,Gr):
    ax[0].plot(*zip(S[u],S[v]),color='tab:red' if g else '0.3',lw=1.2)
    ax[1].plot(*zip(TR[u],TR[v]),color='tab:green',lw=4,alpha=.35)
    ax[1].plot(*zip(R[u],R[v]),color='tab:red' if g else 'k',lw=1)
for a in ax:
    a.plot(*TR[sup].T,'o',color='tab:blue',ms=5); a.set_aspect('equal'); a.axis('off')
ax[0].set_title('1. Straight starting pattern (boundaries straight between supports, interior q = 1)',fontsize=13)
ax[1].set_title('2. Force-density relaxation: interior q = 1, one q per open boundary (red)\n   green = your traced Γ',fontsize=13)
fig.tight_layout(); fig.savefig('/mnt/project-files/mada_form_diagram/mada_relaxation.png',dpi=90)
