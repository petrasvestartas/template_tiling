import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import ForceDiagram
from PIL import Image
f = ForceDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_force_diagram.json')
L = {e: f.edge_length(e) for e in f.edges()}; m = max(L.values())
fig, axs = plt.subplots(1, 5, figsize=(25, 6))
for k, ax in enumerate(axs[:4]):
    for (u, v), l in L.items():
        a = np.array(f.vertex_attributes(u, 'xy')); b = np.array(f.vertex_attributes(v, 'xy'))
        R = np.array([[np.cos(k*np.pi/2), -np.sin(k*np.pi/2)], [np.sin(k*np.pi/2), np.cos(k*np.pi/2)]])
        a, b = R @ a, R @ b
        ax.plot([a[0], b[0]], [a[1], b[1]], color=plt.cm.jet(l/m), lw=1)
    ax.set_aspect('equal'); ax.set_title(f'mine rotated {90*k}'); ax.axis('off')
axs[4].imshow(Image.open('gstar.png')); axs[4].axis('off'); axs[4].set_title('paper')
fig.savefig('force_cmp.png', dpi=70)
