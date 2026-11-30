import sys, json, numpy as np
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram
f = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
M = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))['m_per_image_px']
xy = lambda v: np.array(f.vertex_attributes(v,'xy'))
op = set(f.faces_where(_is_loaded=False))
rows=[]
for fc in f.faces():
    if fc in op: continue
    vs = f.face_vertices(fc); P = np.array([xy(v) for v in vs])
    # boundary face if it shares an edge with an opening face
    nb = [f.halfedge[v][u] for u, v in f.face_halfedges(fc)]
    if not any(x in op for x in nb): continue
    A = 0.5*abs(np.dot(P[:,0], np.roll(P[:,1],1)) - np.dot(P[:,1], np.roll(P[:,0],1)))
    L = max(np.linalg.norm(P[i]-P[(i+1)%len(P)]) for i in range(len(P)))
    rows.append((A/L, fc, len(vs)))
rows.sort()
print('boundary faces', len(rows)); print('thinnest (width m, px):', [(round(w,3), round(w/M,1)) for w,_,_ in rows[:12]])
