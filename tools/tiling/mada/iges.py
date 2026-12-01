"""Minimal IGES 5.3 writer: rational B-spline surfaces (entity 128) and 3D polylines (entity 106, form 12).
Enough to hand a NURBS surface and its trim outline to Rhino (File > Import, .igs) without rhino3dm."""
import datetime


def _fmt(x):
    if isinstance(x, int):
        return str(x)
    return repr(float(x)).replace('e', 'E') if 'e' in repr(float(x)) else repr(float(x))


class IgesWriter:
    def __init__(self, units_mm=False):
        self.entities = []                     # (type, form, params list)
        self.units_mm = units_mm

    def surface(self, ku, kv, du, dv, knots_u, knots_v, P):
        """P: control points [i][j] (i along u, j along v), each (x, y, z); weights 1."""
        nu, nv = len(P), len(P[0])
        assert len(knots_u) == nu + du + 1 and len(knots_v) == nv + dv + 1
        prm = [nu - 1, nv - 1, du, dv, 0, 0, 1, 0, 0]
        prm += list(knots_u) + list(knots_v)
        prm += [1.0] * (nu * nv)
        for j in range(nv):                    # u index runs fastest
            for i in range(nu):
                prm += list(P[i][j])
        prm += [knots_u[du], knots_u[nu], knots_v[dv], knots_v[nv]]
        self.entities.append((128, 0, prm))

    def polyline(self, pts):
        prm = [2, len(pts)]
        for p in pts:
            prm += [p[0], p[1], p[2]]
        self.entities.append((106, 12, prm))

    def write(self, path, author='', product='mada'):
        S = ['MADA ribbed tile vault: faired shell surface (IGES 5.3)']
        now = datetime.datetime.now().strftime('%Y%m%d.%H%M%S')
        unit_flag, unit_name = (2, '2HMM') if self.units_mm else (6, '1HM')
        g = ['1H,', '1H;', f'{len(product)}H{product}', '8Hmada.igs', '4Hwood', '4Hwood', '32', '38', '6', '308', '15',
             f'{len(product)}H{product}', '1.0', str(unit_flag), unit_name, '1', '1.0', f'15H{now}', '1E-06', '100.0',
             f'{len(author)}H{author}' if author else '0H', '0H', '11', '0', f'15H{now}']
        G = _wrap(','.join(g) + ';', 72)
        D, P = [], []
        pline = 1
        for k, (etype, form, prm) in enumerate(self.entities):
            dseq = 2 * k + 1
            text = ','.join([str(etype)] + [_fmt(v) for v in prm]) + ';'
            lines = _wrap(text, 64)
            for ln in lines:
                P.append(f'{ln:<64}{dseq:>8}P{len(P) + 1:>7}')
            D.append(f'{etype:>8}{pline:>8}{0:>8}{0:>8}{0:>8}{0:>8}{0:>8}{0:>8}{"00000000":>8}D{dseq:>7}')
            D.append(f'{etype:>8}{0:>8}{0:>8}{len(lines):>8}{form:>8}{"":>8}{"":>8}{"":>8}{0:>8}D{dseq + 1:>7}')
            pline += len(lines)
        out = [f'{s:<72}S{i + 1:>7}' for i, s in enumerate(S)]
        out += [f'{s:<72}G{i + 1:>7}' for i, s in enumerate(G)]
        out += D + P
        out.append(f'S{len(S):>7}G{len(G):>7}D{len(D):>7}P{len(P):>7}{"":>40}T{1:>7}')
        with open(path, 'w', newline='\r\n') as f:
            f.write('\n'.join(out) + '\n')


def _wrap(text, width):
    """Split a parameter string at commas into lines of at most `width` characters."""
    lines, cur = [], ''
    for tok in text.replace(',', ',\0').replace(';', ';\0').split('\0'):
        if not tok:
            continue
        if len(cur) + len(tok) > width:
            lines.append(cur); cur = ''
        while len(tok) > width:
            lines.append(tok[:width]); tok = tok[width:]
        cur += tok
    if cur:
        lines.append(cur)
    return lines
