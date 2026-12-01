import json
exec(open('formfind_mada.py').read().split('# scale the horizontal')[0].replace('os.path.dirname(os.path.abspath(__file__))','"."'))
inv = {v: i for i, v in V.items()}
E = list(form.edges_where(_is_edge=True))
for (u, v), a in zip(E, form.edges_attribute('_a', keys=E)):
    if a > 2: print(inv.get(u,u), inv.get(v,v), round(a,1), xy[inv[u]], xy[inv[v]], data['supports'].get(str(inv[u])), data['supports'].get(str(inv[v])))
