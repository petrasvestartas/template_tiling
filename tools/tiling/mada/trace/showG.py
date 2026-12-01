import json, numpy as np, sys
from PIL import Image, ImageDraw
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram
form = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True))
P2 = np.load(sys.argv[1]); out = sys.argv[2]
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB').crop((1330,330,1780,599))
S=4; big = im.resize((im.width*S, im.height*S), Image.BICUBIC)
big = Image.blend(big, Image.new('RGB', big.size, 'white'), 0.3); dr = ImageDraw.Draw(big)
for u, v in E:
    (x1,y1),(x2,y2) = P2[k_i[u]], P2[k_i[v]]
    dr.line([(x1*S,-y1*S),(x2*S,-y2*S)], fill='black', width=2)
for v in form.supports():
    x,y = P2[k_i[v]]; dr.ellipse([x*S-6,-y*S-6,x*S+6,-y*S+6], fill='red')
big.save(out)
