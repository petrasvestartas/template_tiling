import sys, numpy as np; sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
exec(open('formfind_mada.py').read().replace('os.path.dirname(os.path.abspath(__file__))','"."'))
xyz = {i: form.vertex_coordinates(v) for i, v in V.items()}
right = [p[2] for p in xyz.values() if p[0] > 4.6]
left = [p[2] for p in xyz.values() if p[0] < 4.0]
print('left lobe max z', round(max(left),2), 'right lobe max z', round(max(right),2))
qs = form.edges_attribute('q', keys=edges); print('q min/max', round(min(qs),3), round(max(qs),3))
